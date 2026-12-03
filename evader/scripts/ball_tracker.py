#!/usr/bin/env python3
"""Ball tracker (ROS 1): fuses camera and LiDAR detections into ball tracks in the odom frame.

Subscribes:  /evade/cam_det, /evade/lidar_det   (evader/BallDetection, any frame; transformed via TF)
Publishes:   /evade/tracks         evader/BallTrackArray, predicted to "now", at publish_rate
             /evade/track_markers  visualization_msgs/MarkerArray: position, velocity arrow,
                                   predicted path (only while someone is watching)

Params: /evade/tracker/* (see config/evader.yaml)

Why odom: the robot itself moves during a dodge. In the robot frame that motion would
look like the ball changing velocity; in odom the ball's motion is its own.
"""
import math
import threading
import time

import numpy as np
import rospy
import tf2_ros
from geometry_msgs.msg import Point
from std_msgs.msg import ColorRGBA
from visualization_msgs.msg import Marker, MarkerArray

from evader import geometry, tracking
from evader.msg import BallDetection, BallTrack, BallTrackArray

SOURCE_BITS = {BallDetection.SOURCE_CAMERA: tracking.SOURCE_CAMERA,
               BallDetection.SOURCE_LIDAR: tracking.SOURCE_LIDAR}


class BallTrackerNode:
    def __init__(self):
        cfg = rospy.get_param("/evade/tracker", {})
        self.tracker = tracking.MultiTracker(tracking.TrackerParams.from_dict(cfg))
        self.odom_frame = cfg.get("odom_frame", "odom")
        self.publish_tentative = bool(cfg.get("publish_tentative", False))
        self.horizon = float(cfg.get("prediction_horizon", 3.0))
        rate = float(cfg.get("publish_rate", 30.0))

        self.lock = threading.Lock()
        self.stats = {"camera": 0, "lidar": 0, "tf_fallback": 0, "dropped": 0}
        self.stats_start = time.monotonic()
        self.reported = set()

        self.tf_buffer = tf2_ros.Buffer(cache_time=rospy.Duration(5.0))
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer)
        self.track_pub = rospy.Publisher("/evade/tracks", BallTrackArray, queue_size=1)
        self.marker_pub = rospy.Publisher("/evade/track_markers", MarkerArray, queue_size=1)
        rospy.Subscriber("/evade/cam_det", BallDetection, self.detection_cb, queue_size=20)
        rospy.Subscriber("/evade/lidar_det", BallDetection, self.detection_cb, queue_size=20)
        self.timer = rospy.Timer(rospy.Duration(1.0 / rate), self.publish_cb)
        rospy.loginfo("ball_tracker: tracking in %s at %.0f Hz", self.odom_frame, rate)

    # ------------------------------------------------------------------ #
    def to_odom(self, det):
        """(z, R) of a detection in the odom frame, or None."""
        p = det.position
        cov = np.array(det.covariance, dtype=float).reshape(3, 3)
        if det.header.frame_id == self.odom_frame:
            return np.array([p.x, p.y]), cov[:2, :2]
        try:
            tf = self.tf_buffer.lookup_transform(self.odom_frame, det.header.frame_id, det.header.stamp,
                                                 rospy.Duration(0.05))
        except tf2_ros.ExtrapolationException:
            # Detection is newer than the latest odom TF (odom runs ~30 Hz): use the latest.
            try:
                tf = self.tf_buffer.lookup_transform(self.odom_frame, det.header.frame_id, rospy.Time(0))
                self.stats["tf_fallback"] += 1
            except (tf2_ros.LookupException, tf2_ros.ConnectivityException, tf2_ros.ExtrapolationException):
                return None
        except (tf2_ros.LookupException, tf2_ros.ConnectivityException) as error:
            rospy.logwarn_throttle(5.0, "ball_tracker: no TF %s <- %s: %s", self.odom_frame,
                                   det.header.frame_id, error)
            return None
        t = geometry.transform_from_msg(tf.transform)
        rot = t[:3, :3]
        z = geometry.apply(t, [p.x, p.y, p.z])[:2]
        r = (rot @ cov @ rot.T)[:2, :2]
        return z, r

    def detection_cb(self, det):
        converted = self.to_odom(det)
        if converted is None:
            self.stats["dropped"] += 1
            return
        z, r = converted
        source = SOURCE_BITS.get(det.source, tracking.SOURCE_CAMERA)
        meas = tracking.Measurement(det.header.stamp.to_sec(), z, r, source)
        with self.lock:
            self.tracker.add_measurement(meas)
        self.stats["lidar" if source == tracking.SOURCE_LIDAR else "camera"] += 1

    # ------------------------------------------------------------------ #
    def publish_cb(self, _event):
        stamp = rospy.Time.now()
        now = stamp.to_sec()
        with self.lock:
            self.tracker.prune(now)
            tracks = [t for t in self.tracker.tracks if t.confirmed or self.publish_tentative]
            out = BallTrackArray()
            out.header.stamp, out.header.frame_id = stamp, self.odom_frame
            for track in tracks:
                out.tracks.append(self.track_msg(track, stamp, now))
            paths = {t.id: t.predict_path(now, self.horizon, 0.1) for t in tracks}
        try:
            self.track_pub.publish(out)
        except rospy.ROSException:
            return                                   # shutting down
        self.announce(out.tracks)
        if self.marker_pub.get_num_connections() > 0:
            self.publish_markers(out, paths)
        self.log_stats()

    def track_msg(self, track, stamp, now):
        x, p = track.state(now)
        speed, sigma = track.speed_stats(now)
        msg = BallTrack()
        msg.header.stamp, msg.header.frame_id = stamp, self.odom_frame
        msg.id = track.id
        msg.confirmed = track.confirmed
        msg.moving = track.is_moving(now)
        msg.position.x, msg.position.y = float(x[0]), float(x[1])
        msg.velocity.x, msg.velocity.y = float(x[2]), float(x[3])
        msg.covariance = [float(v) for v in p.ravel()]
        msg.speed, msg.speed_sigma = speed, sigma
        msg.age = now - track.created
        msg.time_since_update = now - track.last_update
        msg.hits = track.hits
        msg.sources = track.sources
        return msg

    def announce(self, tracks):
        """Log each confirmed track once, so the terminal shows when a ball is picked up."""
        current = set()
        for t in tracks:
            current.add(t.id)
            if t.confirmed and t.id not in self.reported:
                src = "+".join(n for bit, n in ((1, "camera"), (2, "lidar")) if t.sources & bit)
                rospy.loginfo("ball_tracker: track %d confirmed at (%.2f, %.2f), %.2f m/s, from %s",
                              t.id, t.position.x, t.position.y, t.speed, src)
                self.reported.add(t.id)
        self.reported &= current

    def publish_markers(self, out, paths):
        markers = MarkerArray()
        clear = Marker()
        clear.action = Marker.DELETEALL
        markers.markers.append(clear)
        for t in out.tracks:
            color = ColorRGBA(0.1, 0.9, 0.1, 0.9) if t.confirmed else ColorRGBA(0.9, 0.8, 0.1, 0.6)
            if t.moving:
                color = ColorRGBA(1.0, 0.3, 0.1, 0.9)
            base = dict(stamp=out.header.stamp, frame=self.odom_frame)

            sphere = self.marker(base, "track", t.id, Marker.SPHERE, color)
            sphere.pose.position = Point(t.position.x, t.position.y, 0.11)
            sphere.scale.x = sphere.scale.y = sphere.scale.z = 0.22
            markers.markers.append(sphere)

            arrow = self.marker(base, "velocity", t.id, Marker.ARROW, color)
            arrow.points = [Point(t.position.x, t.position.y, 0.11),
                            Point(t.position.x + t.velocity.x, t.position.y + t.velocity.y, 0.11)]
            arrow.scale.x, arrow.scale.y, arrow.scale.z = 0.03, 0.06, 0.08
            markers.markers.append(arrow)

            path = self.marker(base, "path", t.id, Marker.LINE_STRIP, color)
            path.points = [Point(p[0], p[1], 0.02) for p in paths[t.id]]
            path.scale.x = 0.02
            markers.markers.append(path)

            text = self.marker(base, "label", t.id, Marker.TEXT_VIEW_FACING, ColorRGBA(1, 1, 1, 1))
            text.pose.position = Point(t.position.x, t.position.y, 0.35)
            text.scale.z = 0.08
            text.text = "#%d %.2f m/s" % (t.id, t.speed)
            markers.markers.append(text)
        self.marker_pub.publish(markers)

    @staticmethod
    def marker(base, ns, mid, kind, color):
        m = Marker()
        m.header.stamp, m.header.frame_id = base["stamp"], base["frame"]
        m.ns, m.id, m.type, m.action = ns, mid, kind, Marker.ADD
        m.pose.orientation.w = 1.0
        m.color = color
        return m

    def log_stats(self):
        elapsed = time.monotonic() - self.stats_start
        if elapsed < 5.0:
            return
        s = self.stats
        with self.lock:
            n_conf = len(self.tracker.confirmed())
            n_all = len(self.tracker.tracks)
            replays = sum(t.replays for t in self.tracker.tracks)
        rospy.loginfo("ball_tracker: %.1f camera + %.1f lidar det/s, %d confirmed / %d tracks, "
                      "%d late-measurement replays%s", s["camera"] / elapsed, s["lidar"] / elapsed,
                      n_conf, n_all, replays,
                      (", %d dropped (no TF)" % s["dropped"]) if s["dropped"] else "")
        self.stats = {k: 0 for k in s}
        self.stats_start = time.monotonic()


if __name__ == "__main__":
    rospy.init_node("ball_tracker")
    BallTrackerNode()
    rospy.spin()
