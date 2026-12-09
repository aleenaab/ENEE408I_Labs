#!/usr/bin/env python3
"""Ball seeker (ROS 1): find the red ball with the front camera and drive up to it.

Logic: src/evader/seeker.py (tested in test/test_seeker.py). This node only moves data.

Subscribes:  /evade/cam_det (ball detections from the front camera's ball_detector, robot frame),
             /odom, /scan (optional, for obstacles and the exact final distance), /seeker/enable
Publishes:   /cmd_vel, /seeker/state (std_msgs/String, latched), /seeker/ball (PointStamped, robot frame),
             /seeker/arrived (std_msgs/Bool, latched: true while it is at the ball),
             /sound (turtlebot3_msgs/Sound): the robot beeps when it reaches the ball

Pause:   rostopic pub -1 /seeker/enable std_msgs/Bool false      (resume: ... true)
Ctrl+C always stops the robot.
"""
import math
import threading
import time

import numpy as np
import rospy
import tf2_ros
from geometry_msgs.msg import PointStamped, Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool, String

from evader import motion, seeker
from evader.msg import BallDetection

try:                                   # the TurtleBot3 motor board's buzzer
    from turtlebot3_msgs.msg import Sound
except ImportError:                    # not installed: no beep, everything else works
    Sound = None


def yaw_of(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class BallSeekerNode:
    def __init__(self):
        params = seeker.SeekerParams.from_dict(rospy.get_param("/evade/seeker", {}))
        params.ball_radius = 0.5 * float(rospy.get_param("/evade/ball/diameter", 2 * params.ball_radius))
        model = motion.RobotModel.from_dict(rospy.get_param("/evade/robot", {}))
        params.robot_radius = model.radius
        self.seeker = seeker.BallSeeker(params, model,
                                        motion.ControllerGains.from_dict(rospy.get_param("/evade/controller", {})))
        self.use_scan = bool(rospy.get_param("~use_scan", True))
        self.enabled = bool(rospy.get_param("~start_enabled", True))
        self.start_delay = float(rospy.get_param("~start_delay", 3.0))
        self.base_frame = rospy.get_param("~base_frame", "base_footprint")
        rate = float(rospy.get_param("~rate", 20.0))

        self.mouse_follow = bool(rospy.get_param("~mouse_follow", False))
        self.mouse_permit = False
        self.mouse_permit_at = -math.inf
        self.enabled_pub = rospy.Publisher("/mouse_follow/seeker_enabled", Bool, queue_size=1)
        self.lock = threading.Lock()
        if self.mouse_follow:
            rospy.Subscriber("/mouse_follow/permit", Bool, self.permit_cb, queue_size=1)
        self.pose = self.pose_time = None
        self.vel = (0.0, 0.0)
        self.scan_base = None
        self.scan_time = None
        self.scan_tf = None
        self.detections = []
        self.started = rospy.get_time()
        self.last_state = None
        self.last_log = {}
        self.was_enabled = self.enabled

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer)
        self.cmd_pub = rospy.Publisher("/cmd_vel", Twist, queue_size=1)
        self.state_pub = rospy.Publisher("/seeker/state", String, queue_size=1, latch=True)
        self.ball_pub = rospy.Publisher("/seeker/ball", PointStamped, queue_size=1)
        self.arrived_pub = rospy.Publisher("/seeker/arrived", Bool, queue_size=1, latch=True)
        self.sound_pub = rospy.Publisher("/sound", Sound, queue_size=1) if Sound is not None else None
        self.beep = bool(rospy.get_param("~beep", True))
        self.arrived_pub.publish(Bool(False))
        rospy.Subscriber("/evade/cam_det", BallDetection, self.det_cb, queue_size=20)
        rospy.Subscriber("/odom", Odometry, self.odom_cb, queue_size=1)
        if self.use_scan:
            rospy.Subscriber("/scan", LaserScan, self.scan_cb, queue_size=1, buff_size=2 ** 20)
        else:
            rospy.logwarn("ball_seeker: use_scan is false: no obstacle avoidance!")
        rospy.Subscriber("/seeker/enable", Bool, self.enable_cb, queue_size=1)
        rospy.on_shutdown(self.shutdown)
        rospy.loginfo("ball_seeker: %s. Target: stop %.2f m (centre to centre) from the ball. "
                      "Pause with: rostopic pub -1 /seeker/enable std_msgs/Bool false",
                      ("starting in %.0f s" % self.start_delay) if self.enabled else "PAUSED", params.target_distance)
        self.timer = rospy.Timer(rospy.Duration(1.0 / rate), self.tick)

    # ------------------------------------------------------------------ inputs
    def det_cb(self, det):
        if det.header.frame_id not in ("", self.base_frame):
            rospy.logwarn_throttle(10.0, "ball_seeker: detections arrive in %s, expected %s",
                                   det.header.frame_id, self.base_frame)
        with self.lock:
            self.detections.append((det.position.x, det.position.y))

    def odom_cb(self, msg):
        p = msg.pose.pose
        with self.lock:
            self.pose = (p.position.x, p.position.y, yaw_of(p.orientation))
            self.vel = (msg.twist.twist.linear.x, msg.twist.twist.angular.z)
            self.pose_time = rospy.get_time()

    def scan_cb(self, scan):
        if self.scan_tf is None:
            try:
                t = self.tf_buffer.lookup_transform(self.base_frame, scan.header.frame_id, rospy.Time(0),
                                                    rospy.Duration(0.2)).transform
                self.scan_tf = (t.translation.x, t.translation.y, yaw_of(t.rotation))
            except (tf2_ros.LookupException, tf2_ros.ConnectivityException, tf2_ros.ExtrapolationException):
                rospy.logwarn_throttle(5.0, "ball_seeker: no TF %s <- %s; assuming the LiDAR is at the centre",
                                       self.base_frame, scan.header.frame_id)
        r = np.asarray(scan.ranges, dtype=float)
        a = scan.angle_min + scan.angle_increment * np.arange(r.size)
        ok = np.isfinite(r) & (r >= max(scan.range_min, 0.12)) & (r <= scan.range_max)
        pts = np.stack([r[ok] * np.cos(a[ok]), r[ok] * np.sin(a[ok])], axis=1)
        if self.scan_tf is not None:
            x, y, yaw = self.scan_tf
            c, s = math.cos(yaw), math.sin(yaw)
            pts = np.stack([x + c * pts[:, 0] - s * pts[:, 1], y + s * pts[:, 0] + c * pts[:, 1]], axis=1)
        with self.lock:
            self.scan_base = pts
            self.scan_time = rospy.get_time()

    def permit_cb(self, msg):
        with self.lock:
            self.mouse_permit = bool(msg.data)
            self.mouse_permit_at = time.monotonic()

    def enable_cb(self, msg):
        if bool(msg.data) != self.enabled:
            rospy.logwarn("ball_seeker: %s", "RESUMED" if msg.data else "PAUSED")
        self.enabled = bool(msg.data)

    # ------------------------------------------------------------------ loop
    def tick(self, _event):
        now = rospy.get_time()
        base_enabled = self.enabled and now - self.started >= self.start_delay
        if self.mouse_follow:
            self.enabled_pub.publish(Bool(data=base_enabled))
        with self.lock:
            permitted = (not self.mouse_follow or
                         (self.mouse_permit and time.monotonic() - self.mouse_permit_at < 0.3))
            dets, self.detections = self.detections, []
            scan = self.scan_base if (self.scan_time is not None and now - self.scan_time < 1.0) else None
            inp = seeker.SeekerInputs(now=now, pose=self.pose, pose_time=self.pose_time, vel=self.vel,
                                      scan_base=scan, detections=dets,
                                      enabled=base_enabled and permitted)
        if self.use_scan and scan is None and self.pose is not None:
            rospy.logwarn_throttle(5.0, "ball_seeker: no recent /scan: is turtlebot3_robot.launch running?")
        if self.mouse_follow and not inp.enabled:
            # Disarmed/repositioned or waiting for the mouse: discard old manoeuvres.
            # Current detections are ingested below, so resuming can reacquire the ball.
            self.seeker = seeker.BallSeeker(self.seeker.p, self.seeker.model, self.seeker.gains)
        try:
            out = self.seeker.step(inp)
        except Exception as error:                       # never leave the robot driving on a crash
            rospy.logerr_throttle(1.0, "ball_seeker: step failed: %r", error)
            self.cmd_pub.publish(Twist())
            if self.mouse_follow:
                self.enabled_pub.publish(Bool(data=False))
            return

        if inp.enabled or self.mouse_follow:
            cmd = Twist()
            if inp.enabled:
                cmd.linear.x, cmd.angular.z = out.v, out.w
            self.cmd_pub.publish(cmd)
        elif self.was_enabled:
            self.cmd_pub.publish(Twist())               # stop once when paused
        self.was_enabled = inp.enabled

        for event in out.events:
            key = event.split(":")[0]
            if self.last_log.get(key, (None, -1e9))[0] == event and now - self.last_log[key][1] < 2.0:
                continue
            self.last_log[key] = (event, now)
            rospy.loginfo("ball_seeker: %s", event)
        if out.state != self.last_state:
            self.state_pub.publish(String(out.state))
            if (out.state == "ARRIVED") != (self.last_state == "ARRIVED"):
                self.arrived_pub.publish(Bool(out.state == "ARRIVED"))
            self.last_state = out.state
        if out.arrived:
            rospy.logwarn("ball_seeker: *** REACHED THE BALL: %.0f cm in front of it. Holding here; "
                          "it will follow if the ball moves. ***",
                          100 * max(out.ball_range - self.seeker.p.ball_radius - self.seeker.p.robot_radius, 0.0))
            if self.beep and self.sound_pub is not None:
                self.sound_pub.publish(Sound(value=1))
        if math.isfinite(out.ball_range):
            msg = PointStamped()
            msg.header.stamp = rospy.Time.now()
            msg.header.frame_id = self.base_frame
            msg.point.x = out.ball_range * math.cos(out.ball_bearing)
            msg.point.y = out.ball_range * math.sin(out.ball_bearing)
            self.ball_pub.publish(msg)

    def shutdown(self):
        self.timer.shutdown()
        for _ in range(5):
            try:
                self.cmd_pub.publish(Twist())
            except rospy.ROSException:
                break
            time.sleep(0.03)


if __name__ == "__main__":
    rospy.init_node("ball_seeker")
    BallSeekerNode()
    rospy.spin()
