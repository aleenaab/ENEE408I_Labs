#!/usr/bin/env python3
"""Camera ball detector (ROS 1). Evolved from camera_code.py.

Subscribes:  camera/image_raw, camera/camera_info (relative: run one detector per camera, each in
             its camera's namespace, e.g. /front/camera/image_raw), TF target_frame <- optical frame
Publishes:   /evade/cam_det      evader/BallDetection in target_frame (default base_footprint);
                                 every camera's detector publishes here and the tracker fuses them
             ~debug_topic        annotated frames, only while someone is watching
                                 (default debug_image, i.e. /front/debug_image)

Params:
  /evade/ball/diameter, /evade/ball/on_floor     shared ball description
  /evade/camera_detector/*                        see config/evader.yaml
  ~target_frame                                   ("base_footprint")
"""
import math
import threading
import time

import numpy as np
import rospy
import tf2_ros
from cv_bridge import CvBridge, CvBridgeError
from sensor_msgs.msg import CameraInfo, Image

from evader import geometry, vision
from evader.msg import BallDetection

NAN = float("nan")


class BallDetectorNode:
    def __init__(self):
        cfg = rospy.get_param("/evade/camera_detector", {})
        self.params = vision.DetectorParams.from_dict(cfg)
        self.noise = vision.NoiseParams.from_dict(cfg)
        self.fallback_hfov = float(cfg.get("fallback_hfov_deg", 60.0))
        self.debug_period = 1.0 / max(float(cfg.get("debug_rate", 5.0)), 0.1)
        self.ball_diameter = float(rospy.get_param("/evade/ball/diameter", 0.22))
        self.on_floor = bool(rospy.get_param("/evade/ball/on_floor", True))
        self.target_frame = rospy.get_param("~target_frame", "base_footprint")
        self.tag = "ball_detector[%s]" % (rospy.get_namespace().strip("/") or "camera")
        rospy.loginfo(self.tag + ": diameter=%.3f m, on_floor=%s, hsv=%s",
                      self.ball_diameter, self.on_floor, self.params.hsv_ranges)

        self.bridge = CvBridge()
        self.lock = threading.Lock()
        self.camera_info = None          # latest CameraInfo
        self.camera = None               # PinholeCamera matching the current image size
        self.warned_uncalibrated = False
        self.mount = {}                  # frame_id -> cached 4x4 T_target_optical (static)
        self.last_debug = 0.0

        # Stats, logged every 5 s
        self.n_frames = self.n_detections = self.n_disagree = 0
        self.proc_time = 0.0
        self.latency_sum = self.latency_max = 0.0   # image capture -> detector start (s)
        self.n_skipped = 0                          # frames dropped because we were still busy
        self.last_seq = None
        self.stats_start = time.monotonic()

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer)

        self.det_pub = rospy.Publisher("/evade/cam_det", BallDetection, queue_size=5)
        self.debug_pub = rospy.Publisher(rospy.get_param("~debug_topic", "debug_image"), Image, queue_size=1)
        rospy.Subscriber("camera/camera_info", CameraInfo, self.info_callback, queue_size=1)
        rospy.Subscriber("camera/image_raw", Image, self.image_callback,
                         queue_size=1, buff_size=2 ** 24)
        rospy.loginfo(self.tag + ": waiting for %s", rospy.resolve_name("camera/image_raw"))

    # ------------------------------------------------------------------ #
    def info_callback(self, info):
        if info.K[0] <= 0.0:
            return
        with self.lock:
            if self.camera_info is None:
                rospy.loginfo(self.tag + ": got calibration fx=%.1f fy=%.1f (%dx%d)",
                              info.K[0], info.K[4], info.width, info.height)
            self.camera_info = info

    def camera_for(self, width, height):
        """Intrinsics for this image size: calibration if we have it, else an FOV guess."""
        with self.lock:
            info = self.camera_info
        cam = self.camera
        if cam is not None and cam.width == width and cam.height == height \
                and (cam.calibrated or info is None):
            return cam
        if info is not None:
            cam = vision.PinholeCamera.from_camera_info(info).scaled_to(width, height)
        else:
            cam = vision.PinholeCamera.from_fov(width, height, self.fallback_hfov)
            if not self.warned_uncalibrated:
                rospy.logwarn(self.tag + ": no /camera/camera_info, assuming %.0f deg HFOV. "
                              "Ranges will be rough until the camera is calibrated.", self.fallback_hfov)
                self.warned_uncalibrated = True
        self.camera = cam
        return cam

    def mount_transform(self, frame_id):
        """T_target_optical. The camera is bolted on, so look it up once and cache it."""
        t = self.mount.get(frame_id)
        if t is not None:
            return t
        try:
            msg = self.tf_buffer.lookup_transform(self.target_frame, frame_id, rospy.Time(0),
                                                  rospy.Duration(0.05))
        except (tf2_ros.LookupException, tf2_ros.ConnectivityException,
                tf2_ros.ExtrapolationException) as error:
            rospy.logwarn_throttle(2.0, self.tag + ": no TF %s <- %s yet (%s). Is the camera "
                                   "static_transform_publisher running?", self.target_frame, frame_id, error)
            return None
        t = geometry.transform_from_msg(msg.transform)
        self.mount[frame_id] = t
        cam_pos = t[:3, 3]
        look = t[:3, :3] @ np.array([0.0, 0.0, 1.0])
        rospy.loginfo(self.tag + ": camera at (%.3f, %.3f, %.3f) m looking yaw=%.1f deg, "
                      "down %.1f deg", cam_pos[0], cam_pos[1], cam_pos[2],
                      math.degrees(math.atan2(look[1], look[0])),
                      math.degrees(math.asin(max(-1.0, min(1.0, -look[2])))))
        return t

    # ------------------------------------------------------------------ #
    def image_callback(self, msg):
        started = time.monotonic()
        latency = rospy.get_time() - msg.header.stamp.to_sec()
        if 0.0 <= latency < 5.0:
            self.latency_sum += latency
            self.latency_max = max(self.latency_max, latency)
        if self.last_seq is not None and msg.header.seq > self.last_seq + 1:
            self.n_skipped += msg.header.seq - self.last_seq - 1
        self.last_seq = msg.header.seq
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        except CvBridgeError as error:
            rospy.logwarn_throttle(2.0, self.tag + ": image conversion failed: %s", error)
            return

        height, width = frame.shape[:2]
        camera = self.camera_for(width, height)
        t_target_optical = self.mount_transform(msg.header.frame_id or "camera_optical_frame")

        cand, _, candidates = vision.detect_ball(frame, self.params)
        estimate = None
        if cand is not None and t_target_optical is not None:
            estimate = vision.estimate_position(cand, camera, t_target_optical,
                                                self.ball_diameter, self.noise, self.on_floor)
        if estimate is not None:
            self.publish_detection(msg.header.stamp, cand, estimate)

        self.proc_time += time.monotonic() - started
        self.n_frames += 1
        self.n_detections += estimate is not None
        self.n_disagree += bool(estimate is not None and estimate.cues_disagree)
        self.maybe_publish_debug(msg, frame, cand, estimate, candidates[1:], camera)
        self.maybe_log_stats()

    def publish_detection(self, stamp, cand, est):
        det = BallDetection()
        det.header.stamp = stamp                 # capture time, so the tracker can compensate latency
        det.header.frame_id = self.target_frame
        det.source = BallDetection.SOURCE_CAMERA
        det.position.x, det.position.y, det.position.z = (float(v) for v in est.position)
        det.covariance = [float(v) for v in est.covariance.ravel()]
        det.range = est.range
        det.bearing = est.bearing
        det.range_size = est.range_size
        det.range_ground = est.range_ground
        det.radius_px = cand.radius
        det.score = cand.score
        self.det_pub.publish(det)

    def maybe_publish_debug(self, msg, frame, cand, estimate, others, camera):
        now = time.monotonic()
        if now - self.last_debug < self.debug_period or self.debug_pub.get_num_connections() == 0:
            return
        self.last_debug = now
        status = "%s | %s" % ("calibrated" if camera.calibrated else "UNCALIBRATED",
                              "ball" if estimate is not None else "no ball")
        if estimate is not None:
            status += " s=%.2f g=%.2f" % (estimate.range_size, estimate.range_ground)
        vision.draw_overlay(frame, cand, estimate, status, others)
        out = self.bridge.cv2_to_imgmsg(frame, encoding="bgr8")
        out.header = msg.header
        self.debug_pub.publish(out)

    def maybe_log_stats(self):
        elapsed = time.monotonic() - self.stats_start
        if elapsed < 5.0:
            return
        if self.n_frames:
            rospy.loginfo(self.tag + ": %.1f fps in, detections %d/%d, %.1f ms/frame, image age %.0f ms "
                          "(max %.0f), %d frames skipped%s",
                          self.n_frames / elapsed, self.n_detections, self.n_frames,
                          1000.0 * self.proc_time / self.n_frames,
                          1000.0 * self.latency_sum / self.n_frames, 1000.0 * self.latency_max, self.n_skipped,
                          (", size/floor ranges disagreed %d times (check ball diameter and camera "
                           "tilt)" % self.n_disagree) if self.n_disagree else "")
        self.n_frames = self.n_detections = self.n_disagree = self.n_skipped = 0
        self.proc_time = self.latency_sum = self.latency_max = 0.0
        self.stats_start = time.monotonic()


if __name__ == "__main__":
    rospy.init_node("ball_detector")
    BallDetectorNode()
    rospy.spin()
