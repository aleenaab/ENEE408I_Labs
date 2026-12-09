#!/usr/bin/env python3
"""LiDAR ball detector (ROS 1).

Learns a background of the static world (in odom) from the first scans, then reports
new compact objects of the ball's size as BallDetection messages.

Subscribes:  /scan, TF odom <- laser frame, /evade/reset_background (std_msgs/Empty)
Publishes:   /evade/lidar_det         evader/BallDetection in odom (one message per ball-like cluster)
             /evade/lidar_markers     visualization_msgs/MarkerArray (only while someone is watching)
             /evade/lidar_background  nav_msgs/OccupancyGrid, latched (view in rviz)

Params: /evade/lidar_detector/*, /evade/ball/diameter (see config/evader.yaml)

The ball must be taller than the scan plane (~0.18 m above the floor on a Burger)
or the LiDAR cannot see it at all.
"""
import math
import threading
import time

import numpy as np
import rospy
import tf2_ros
from geometry_msgs.msg import Point
from nav_msgs.msg import OccupancyGrid
from sensor_msgs.msg import LaserScan
from std_msgs.msg import ColorRGBA, Empty
from visualization_msgs.msg import Marker, MarkerArray

from evader import geometry, lidar
from evader.msg import BallDetection

NAN = float("nan")


def yaw_of(rotation):
    q = rotation
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class LidarDetectorNode:
    def __init__(self):
        cfg = rospy.get_param("/evade/lidar_detector", {})
        self.params = lidar.LidarParams.from_dict(cfg)
        self.odom_frame = cfg.get("odom_frame", "odom")
        self.time_offset = float(cfg.get("scan_time_offset", 0.0))
        # When each beam was measured. The LDS-01 driver (hls_lfcd_lds_driver) stamps the scan
        # AFTER the full 0.2 s rotation, so beam i was taken at stamp - period * (1 - i/N).
        #   end:   stamp = end of rotation (LDS-01 default)    start: stamp = start of rotation
        #   time_increment: trust scan.time_increment           none:  every beam at the stamp
        self.beam_timing = str(cfg.get("beam_timing", "end"))
        # Rotation period. 0 = measure it from the scan stamps (LDS-01 ~5 Hz, LDS-02 ~9-10 Hz).
        self.fixed_period = float(cfg.get("scan_period", 0.0))
        self.scan_period = self.fixed_period or 0.2
        self.last_stamp = None
        self.period_reported = False
        # Turning faster than this during one scan -> use the wider background padding.
        self.motion_yaw = math.radians(float(cfg.get("motion_yaw_deg", 3.0)))
        self.motion_dist = float(cfg.get("motion_dist", 0.02))
        self.ball_radius = 0.5 * float(rospy.get_param("/evade/ball/diameter", 0.22))
        if self.ball_radius * 2 < 0.19:
            rospy.logwarn("lidar_detector: a %.2f m ball is probably shorter than the LiDAR scan plane "
                          "(~0.18 m); the LiDAR may never see it", 2 * self.ball_radius)

        self.lock = threading.Lock()
        self.grid = None
        self.ref_pose = None
        self.stats = {"scans": 0, "fg": 0, "balls": 0, "rejected": 0, "tf_fail": 0, "moving": 0}
        self.stats_start = time.monotonic()

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer)
        self.det_pub = rospy.Publisher("/evade/lidar_det", BallDetection, queue_size=10)
        self.marker_pub = rospy.Publisher("/evade/lidar_markers", MarkerArray, queue_size=1)
        self.grid_pub = rospy.Publisher("/evade/lidar_background", OccupancyGrid, queue_size=1, latch=True)
        rospy.Subscriber("/evade/reset_background", Empty, self.reset_cb, queue_size=1)
        rospy.Subscriber("/scan", LaserScan, self.scan_cb, queue_size=1, buff_size=2 ** 20)
        rospy.loginfo("lidar_detector: ball radius %.3f m. Keep the area clear while the background "
                      "is learned (%d scans).", self.ball_radius, self.params.reference_scans)

    def reset_cb(self, _msg):
        with self.lock:
            self.grid = None
            self.ref_pose = None
        rospy.loginfo("lidar_detector: background reset; relearning")

    # ------------------------------------------------------------------ #
    def sensor_pose(self, frame, stamp):
        """(x, y, yaw) of the laser in odom at the scan time."""
        try:
            tf = self.tf_buffer.lookup_transform(self.odom_frame, frame, stamp, rospy.Duration(0.1))
        except tf2_ros.ExtrapolationException:
            try:  # scan stamped slightly newer than the latest odom: use the latest
                tf = self.tf_buffer.lookup_transform(self.odom_frame, frame, rospy.Time(0))
            except (tf2_ros.LookupException, tf2_ros.ConnectivityException, tf2_ros.ExtrapolationException):
                return None
        except (tf2_ros.LookupException, tf2_ros.ConnectivityException) as error:
            rospy.logwarn_throttle(5.0, "lidar_detector: no TF %s <- %s: %s", self.odom_frame, frame, error)
            return None
        t = tf.transform
        return t.translation.x, t.translation.y, yaw_of(t.rotation)

    def beam_time(self, scan, index):
        """rospy.Time at which beam `index` (may be fractional) was measured."""
        n = max(len(scan.ranges), 1)
        if self.beam_timing == "end":
            offset = -self.scan_period * (1.0 - index / n)
        elif self.beam_timing == "start":
            offset = self.scan_period * index / n
        elif self.beam_timing == "time_increment" and 0.0 < scan.time_increment < 0.01:
            offset = index * scan.time_increment
        else:
            offset = 0.0
        return scan.header.stamp + rospy.Duration.from_sec(offset + self.time_offset)

    def update_period(self, stamp):
        """Track the real rotation period from consecutive scan stamps."""
        t = stamp.to_sec()
        if self.last_stamp is not None and not self.fixed_period:
            dt = t - self.last_stamp
            if 0.03 < dt < 0.5:
                self.scan_period = 0.9 * self.scan_period + 0.1 * dt
                if not self.period_reported and self.stats["scans"] > 20:
                    rospy.loginfo("lidar_detector: LiDAR rotates at %.1f Hz (%.3f s per scan)",
                                  1.0 / self.scan_period, self.scan_period)
                    self.period_reported = True
        self.last_stamp = t

    def scan_cb(self, scan):
        self.update_period(scan.header.stamp)
        n = len(scan.ranges)
        # Pose at the first and last beam; every beam gets an interpolated pose (de-skew).
        pose0 = self.sensor_pose(scan.header.frame_id, self.beam_time(scan, 0))
        pose1 = self.sensor_pose(scan.header.frame_id, self.beam_time(scan, n - 1))
        if pose0 is None or pose1 is None:
            self.stats["tf_fail"] += 1
            return
        pose = ((pose0[0] + pose1[0]) / 2, (pose0[1] + pose1[1]) / 2,
                pose0[2] + 0.5 * geometry.wrap_angle(pose1[2] - pose0[2]))
        moving = (abs(geometry.wrap_angle(pose1[2] - pose0[2])) > self.motion_yaw or
                  math.hypot(pose1[0] - pose0[0], pose1[1] - pose0[1]) > self.motion_dist)
        angles, ranges, valid, xy = lidar.scan_to_points(
            scan.ranges, scan.angle_min, scan.angle_increment, scan.range_min, scan.range_max, self.params)
        fraction = np.arange(n) / max(n - 1, 1)
        pts_odom = lidar.deskew_to_frame(xy, pose0, pose1, fraction)
        full_circle = abs(scan.angle_increment) * len(scan.ranges) > 2.0 * math.pi - 2.0 * abs(scan.angle_increment)

        with self.lock:
            if self.grid is None or not self.grid.ready:
                self.learn_reference(pts_odom[valid], pose)
                return
            grid = self.grid

        fg = valid & grid.foreground(pts_odom, wide=moving)
        balls, rejected = lidar.detect_balls(angles, ranges, xy, fg, scan.angle_increment,
                                             self.ball_radius, self.params, wraps=full_circle)
        try:
            for ball in balls:
                f = ball.beam_index / max(n - 1, 1)
                ball_pose = (pose0[0] + f * (pose1[0] - pose0[0]), pose0[1] + f * (pose1[1] - pose0[1]),
                             pose0[2] + f * geometry.wrap_angle(pose1[2] - pose0[2]))
                self.publish_ball(scan, ball, ball_pose)
        except rospy.ROSException:
            return                                   # shutting down
        with self.lock:
            if not moving and grid.learn(pts_odom[fg]):   # only learn from clean (still) scans
                self.publish_grid(grid)

        self.stats["scans"] += 1
        self.stats["moving"] = self.stats.get("moving", 0) + int(moving)
        self.stats["fg"] += int(fg.sum())
        self.stats["balls"] += len(balls)
        self.stats["rejected"] += len(rejected)
        if self.marker_pub.get_num_connections() > 0:
            self.publish_markers(scan.header.stamp, balls, rejected, pose)
        self.log_stats()

    def learn_reference(self, pts, pose):
        """Accumulate background scans; restart if the robot moves meanwhile."""
        if self.grid is None or (self.ref_pose is not None and
                                 (math.hypot(pose[0] - self.ref_pose[0], pose[1] - self.ref_pose[1]) > 0.02
                                  or abs(geometry.wrap_angle(pose[2] - self.ref_pose[2])) > math.radians(2))):
            if self.grid is not None:
                rospy.logwarn("lidar_detector: robot moved while learning the background; restarting")
            self.grid = lidar.BackgroundGrid(pose[:2], self.params)
            self.ref_pose = pose
        self.grid.add_reference(pts)
        if self.grid.ready:
            rospy.loginfo("lidar_detector: background ready (%d cells occupied)", int(self.grid.hits.sum()))
            self.publish_grid(self.grid)

    # ------------------------------------------------------------------ #
    def publish_ball(self, scan, ball, pose):
        x, y, yaw = pose
        c, s = math.cos(yaw), math.sin(yaw)
        rot = np.array([[c, -s], [s, c]])
        centre = rot @ ball.center + np.array([x, y])
        cov2 = rot @ ball.covariance @ rot.T

        stamp = self.beam_time(scan, ball.beam_index)

        det = BallDetection()
        det.header.stamp = stamp
        det.header.frame_id = self.odom_frame
        det.source = BallDetection.SOURCE_LIDAR
        det.position.x, det.position.y, det.position.z = float(centre[0]), float(centre[1]), self.ball_radius
        cov = np.zeros((3, 3))
        cov[:2, :2] = cov2
        cov[2, 2] = 0.01 ** 2
        det.covariance = [float(v) for v in cov.ravel()]
        det.range = ball.range
        det.bearing = math.atan2(centre[1], centre[0])
        det.range_size = det.range_ground = NAN
        det.radius_px = NAN
        det.score = float(ball.n_points)
        self.det_pub.publish(det)

    def publish_grid(self, grid):
        msg = OccupancyGrid()
        msg.header.stamp = rospy.Time.now()
        msg.header.frame_id = self.odom_frame
        msg.info.resolution = grid.res
        msg.info.width = msg.info.height = grid.n
        msg.info.origin.position.x, msg.info.origin.position.y = float(grid.origin[0]), float(grid.origin[1])
        msg.info.origin.orientation.w = 1.0
        # grid arrays are [ix, iy]; OccupancyGrid is row-major with rows along y
        msg.data = (grid.background.T.astype(np.int8) * 100).ravel().tolist()
        self.grid_pub.publish(msg)

    def publish_markers(self, stamp, balls, rejected, pose):
        x, y, yaw = pose
        markers = MarkerArray()
        clear = Marker()
        clear.action = Marker.DELETEALL
        markers.markers.append(clear)
        for i, ball in enumerate(balls):
            centre = lidar.to_frame(ball.center[None, :], x, y, yaw)[0]
            m = Marker()
            m.header.stamp, m.header.frame_id = stamp, self.odom_frame
            m.ns, m.id, m.type, m.action = "ball", i, Marker.CYLINDER, Marker.ADD
            m.pose.position.x, m.pose.position.y, m.pose.position.z = centre[0], centre[1], self.ball_radius
            m.pose.orientation.w = 1.0
            m.scale.x = m.scale.y = 2 * self.ball_radius
            m.scale.z = 0.05
            m.color = ColorRGBA(0.1, 0.9, 0.1, 0.8)
            markers.markers.append(m)
        if rejected:
            m = Marker()
            m.header.stamp, m.header.frame_id = stamp, self.odom_frame
            m.ns, m.id, m.type, m.action = "rejected", 0, Marker.POINTS, Marker.ADD
            m.pose.orientation.w = 1.0
            m.scale.x = m.scale.y = 0.03
            m.color = ColorRGBA(0.6, 0.6, 0.6, 0.8)
            for rej in rejected:
                for p in lidar.to_frame(rej.points, x, y, yaw):
                    m.points.append(Point(p[0], p[1], 0.18))
            markers.markers.append(m)
        self.marker_pub.publish(markers)

    def log_stats(self):
        elapsed = time.monotonic() - self.stats_start
        if elapsed < 5.0:
            return
        s = self.stats
        n = max(s["scans"], 1)
        rospy.loginfo("lidar_detector: %.1f scans/s (%d while moving), %.1f foreground pts/scan, "
                      "%d ball detections, %d rejected clusters%s", s["scans"] / elapsed, s["moving"],
                      s["fg"] / n, s["balls"], s["rejected"],
                      (", %d TF failures" % s["tf_fail"]) if s["tf_fail"] else "")
        self.stats = {k: 0 for k in s}
        self.stats_start = time.monotonic()


if __name__ == "__main__":
    rospy.init_node("lidar_detector")
    LidarDetectorNode()
    rospy.spin()
