#!/usr/bin/env python3
"""Evader brain (ROS 1): decides when and where to dodge, drives the robot, and brings it home.

All the logic is in src/evader/brain.py (state machine), threat.py, planner.py, motion.py
and icp.py, and is tested without ROS (test/test_brain.py, tools/sim_dodge.py). This node
only moves data in and out.

Subscribes:  /odom, /scan, /evade/tracks, /evade/enable (std_msgs/Bool)
Publishes:   /cmd_vel                  only while enabled (the robot starts DISABLED = dry run)
             /evade/status             evader/EvadeStatus every cycle
             /evade/state              std_msgs/String, latched, on change
             /evade/shield_cmd         std_msgs/Bool, latched, on change
             /evade/reset_background   std_msgs/Empty when odometry drift was corrected a lot
             /evade/plan_markers       rviz: planned path, home, safe spot (only while watched)

Arm it:      rostopic pub -1 /evade/enable std_msgs/Bool true
Disarm:      rostopic pub -1 /evade/enable std_msgs/Bool false
"""
import math
import os
import threading
import time

import numpy as np
import rospy
import tf2_ros
import yaml
from geometry_msgs.msg import Point, Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool, ColorRGBA, Empty, String
from visualization_msgs.msg import Marker, MarkerArray

from evader import brain, motion, planner, threat
from evader.msg import BallTrackArray, EvadeStatus


def yaw_of(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def load_robot_model():
    cfg = dict(rospy.get_param("/evade/robot", {}))
    path = rospy.get_param("~dynamics_file", "") or cfg.pop("dynamics_file", "")
    if path:
        path = os.path.expanduser(path)
        try:
            with open(path) as handle:
                summary = (yaml.safe_load(handle) or {}).get("summary", {})
            measured = {k: v for k, v in summary.items() if v is not None}
            cfg.update(measured)
            rospy.loginfo("evader_brain: robot dynamics from %s: %s", path, measured)
        except (OSError, yaml.YAMLError) as error:
            rospy.logwarn("evader_brain: could not read dynamics file %s (%s); using config values", path, error)
    return motion.RobotModel.from_dict(cfg)


class EvaderBrainNode:
    def __init__(self):
        model = load_robot_model()
        ball_radius = 0.5 * float(rospy.get_param("/evade/ball/diameter", 0.22))
        tp = threat.ThreatParams.from_dict(dict({"robot_radius": model.radius, "ball_radius": ball_radius},
                                                **rospy.get_param("/evade/threat", {})))
        self.params = brain.BrainParams.from_dict(rospy.get_param("/evade/brain", {}))
        self.params.use_scan = bool(rospy.get_param("~use_scan", self.params.use_scan))
        self.brain = brain.EvaderBrain(self.params, model,
                                       motion.ControllerGains.from_dict(rospy.get_param("/evade/controller", {})),
                                       tp, planner.PlannerParams.from_dict(rospy.get_param("/evade/planner", {})))
        started = time.monotonic()
        cached = self.brain.planner.warm_up()
        rospy.loginfo("evader_brain: pre-computed %d dodge trajectories in %.1f s", cached,
                      time.monotonic() - started)
        self.base_frame = rospy.get_param("~base_frame", "base_footprint")
        self.enabled = bool(rospy.get_param("~start_enabled", False))
        rate = float(rospy.get_param("~rate", 20.0))
        rospy.loginfo("evader_brain: %s; robot %s; threat %s", "ENABLED" if self.enabled else
                      "DISABLED (dry run) - arm with: rostopic pub -1 /evade/enable std_msgs/Bool true",
                      model, tp)

        self.lock = threading.Lock()
        self.pose = self.pose_time = None
        self.vel = (0.0, 0.0)
        self.scan_base = self.scan_time = None
        self.tracks, self.tracks_time = [], None
        self.scan_tf = None
        self.last_state = None
        self.last_shield = None
        self.last_log = {}
        self.was_enabled = self.enabled

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer)
        self.cmd_pub = rospy.Publisher("/cmd_vel", Twist, queue_size=1)
        self.status_pub = rospy.Publisher("/evade/status", EvadeStatus, queue_size=1)
        self.state_pub = rospy.Publisher("/evade/state", String, queue_size=1, latch=True)
        self.shield_pub = rospy.Publisher("/evade/shield_cmd", Bool, queue_size=1, latch=True)
        self.reset_pub = rospy.Publisher("/evade/reset_background", Empty, queue_size=1)
        self.marker_pub = rospy.Publisher("/evade/plan_markers", MarkerArray, queue_size=1)
        rospy.Subscriber("/odom", Odometry, self.odom_cb, queue_size=1)
        if self.params.use_scan:
            rospy.Subscriber("/scan", LaserScan, self.scan_cb, queue_size=1, buff_size=2 ** 20)
        else:
            rospy.logwarn("evader_brain: use_scan is false: NO obstacle checks, NO safety stop, NO re-alignment")
        rospy.Subscriber("/evade/tracks", BallTrackArray, self.tracks_cb, queue_size=1)
        rospy.Subscriber("/evade/enable", Bool, self.enable_cb, queue_size=1)
        rospy.on_shutdown(self.shutdown)
        self.timer = rospy.Timer(rospy.Duration(1.0 / rate), self.tick)

    # ------------------------------------------------------------------ inputs
    def odom_cb(self, msg):
        p = msg.pose.pose
        with self.lock:
            self.pose = (p.position.x, p.position.y, yaw_of(p.orientation))
            self.vel = (msg.twist.twist.linear.x, msg.twist.twist.angular.z)
            self.pose_time = msg.header.stamp.to_sec() if msg.header.stamp.to_sec() > 0 else rospy.get_time()

    def scan_cb(self, scan):
        if self.scan_tf is None:
            try:
                tf = self.tf_buffer.lookup_transform(self.base_frame, scan.header.frame_id, rospy.Time(0),
                                                     rospy.Duration(0.2))
            except (tf2_ros.LookupException, tf2_ros.ConnectivityException,
                    tf2_ros.ExtrapolationException) as error:
                rospy.logwarn_throttle(5.0, "evader_brain: no TF %s <- %s (%s); assuming the LiDAR sits on "
                                       "the robot centre", self.base_frame, scan.header.frame_id, error)
                tf = None
            if tf is not None:
                t = tf.transform
                self.scan_tf = (t.translation.x, t.translation.y, yaw_of(t.rotation))
            else:
                self.scan_tf = None
        r = np.asarray(scan.ranges, dtype=float)
        a = scan.angle_min + scan.angle_increment * np.arange(r.size)
        ok = np.isfinite(r) & (r >= max(scan.range_min, 0.1)) & (r <= scan.range_max)
        pts = np.stack([r[ok] * np.cos(a[ok]), r[ok] * np.sin(a[ok])], axis=1)
        if self.scan_tf is not None:
            x, y, yaw = self.scan_tf
            c, s = math.cos(yaw), math.sin(yaw)
            pts = np.stack([x + c * pts[:, 0] - s * pts[:, 1], y + s * pts[:, 0] + c * pts[:, 1]], axis=1)
        with self.lock:
            self.scan_base = pts
            self.scan_time = rospy.get_time()

    def tracks_cb(self, msg):
        tracks = []
        for t in msg.tracks:
            x = np.array([t.position.x, t.position.y, t.velocity.x, t.velocity.y])
            p = np.array(t.covariance, dtype=float).reshape(4, 4)
            tracks.append(threat.TrackState(t.id, x, p, t.header.stamp.to_sec() or msg.header.stamp.to_sec(),
                                            t.moving, t.confirmed, t.age, t.sources))
        with self.lock:
            self.tracks = tracks
            self.tracks_time = rospy.get_time()

    def enable_cb(self, msg):
        if bool(msg.data) != self.enabled:
            rospy.logwarn("evader_brain: %s", "ARMED - the robot will move" if msg.data else
                          "DISARMED - dry run only")
        self.enabled = bool(msg.data)

    # ------------------------------------------------------------------ control loop
    def tick(self, _event):
        now = rospy.get_time()
        with self.lock:
            inp = brain.BrainInputs(now=now, pose=self.pose, vel=self.vel, pose_time=self.pose_time,
                                    scan_base=self.scan_base, scan_time=self.scan_time,
                                    tracks=list(self.tracks), tracks_time=self.tracks_time,
                                    enabled=self.enabled)
        started = time.monotonic()
        try:
            out = self.brain.step(inp)
        except Exception as error:                      # never leave the robot driving on a crash
            rospy.logerr_throttle(1.0, "evader_brain: step failed: %r", error)
            self.cmd_pub.publish(Twist())
            return
        elapsed = time.monotonic() - started
        if elapsed > 0.08:
            rospy.logwarn_throttle(5.0, "evader_brain: control step took %.0f ms", 1000 * elapsed)

        if self.enabled:
            cmd = Twist()
            cmd.linear.x, cmd.angular.z = out.v, out.w
            self.cmd_pub.publish(cmd)
        elif self.was_enabled:
            self.cmd_pub.publish(Twist())               # stop once when disarmed, then leave /cmd_vel alone
        self.was_enabled = self.enabled

        for event in out.events:
            self.log_event(event, now)
        if out.state != self.last_state:
            self.state_pub.publish(String(out.state))
            self.last_state = out.state
        if out.shield != self.last_shield:
            self.shield_pub.publish(Bool(out.shield))
            self.last_shield = out.shield
        if out.reset_background:
            self.reset_pub.publish(Empty())
        self.publish_status(out)
        if self.marker_pub.get_num_connections() > 0:
            self.publish_markers(out)

    def log_event(self, event, now):
        """Log state changes and decisions; repeat identical chatter at most every 2 s."""
        key = event.split(":")[0]
        if self.last_log.get(key, (None, -1e9))[0] == event and now - self.last_log[key][1] < 2.0:
            return
        self.last_log[key] = (event, now)
        loud = event.startswith(("THREAT", "DODGING", "DEFENDING")) or "-> DEFENDING" in event \
            or "-> DODGING" in event or "safety stop" in event
        (rospy.logwarn if loud else rospy.loginfo)("evader_brain: %s", event)

    def publish_status(self, out):
        msg = EvadeStatus()
        msg.header.stamp = rospy.Time.now()
        msg.header.frame_id = "odom"
        msg.state, msg.enabled, msg.shield = out.state, self.enabled, out.shield
        t = out.threat
        if t is not None:
            msg.is_threat, msg.track_id = t.is_threat, t.track_id
            msg.time_to_impact, msg.miss_distance, msg.ball_speed = t.time_to_impact, t.miss_distance, t.speed
        else:
            msg.time_to_impact = msg.miss_distance = float("inf")
        p = out.plan
        if p is not None and out.state in ("DODGING", "DEFENDING", "DISABLED", "HOLDING"):
            msg.plan, msg.plan_feasible = p.name, p.feasible
            msg.plan_clearance, msg.plan_contact_clearance = p.ball_clearance, p.contact_clearance
        elif self.brain.executor is not None:
            msg.plan = self.brain.executor.name
        if out.home is not None:
            msg.home.x, msg.home.y, msg.home.theta = out.home
        msg.command_v, msg.command_w = out.v, out.w
        self.status_pub.publish(msg)

    def publish_markers(self, out):
        markers = MarkerArray()
        clear = Marker()
        clear.action = Marker.DELETEALL
        markers.markers.append(clear)
        stamp = rospy.Time.now()

        def marker(ns, kind, color):
            m = Marker()
            m.header.stamp, m.header.frame_id = stamp, "odom"
            m.ns, m.id, m.type, m.action = ns, 0, kind, Marker.ADD
            m.pose.orientation.w = 1.0
            m.color = color
            return m

        if out.home is not None:
            home = marker("home", Marker.ARROW, ColorRGBA(0.2, 0.5, 1.0, 0.9))
            hx, hy, hyaw = out.home
            home.points = [Point(hx, hy, 0.01), Point(hx + 0.25 * math.cos(hyaw), hy + 0.25 * math.sin(hyaw), 0.01)]
            home.scale.x, home.scale.y, home.scale.z = 0.03, 0.08, 0.08
            markers.markers.append(home)
        p = out.plan
        if p is not None and out.state in ("DODGING", "DEFENDING", "DISABLED"):
            color = ColorRGBA(0.1, 0.9, 0.3, 0.9) if p.feasible else ColorRGBA(1.0, 0.2, 0.1, 0.9)
            path = marker("plan", Marker.LINE_STRIP, color)
            path.points = [Point(x, y, 0.02) for x, y in p.poses[::2, :2]]
            path.scale.x = 0.025
            markers.markers.append(path)
            spot = marker("safe_spot", Marker.CYLINDER, color)
            spot.pose.position = Point(p.poses[-1, 0], p.poses[-1, 1], 0.01)
            spot.scale.x = spot.scale.y = 2 * self.brain.model.radius
            spot.scale.z = 0.01
            markers.markers.append(spot)
        text = marker("state", Marker.TEXT_VIEW_FACING, ColorRGBA(1, 1, 1, 1))
        if out.home is not None:
            text.pose.position = Point(out.home[0], out.home[1], 0.45)
        text.scale.z = 0.1
        text.text = out.state + ("" if self.enabled else " (dry run)") + (" SHIELD" if out.shield else "")
        markers.markers.append(text)
        self.marker_pub.publish(markers)

    def shutdown(self):
        self.timer.shutdown()
        for _ in range(5):
            try:
                self.cmd_pub.publish(Twist())
            except rospy.ROSException:
                break
            time.sleep(0.03)


if __name__ == "__main__":
    rospy.init_node("evader_brain")
    EvaderBrainNode()
    rospy.spin()
