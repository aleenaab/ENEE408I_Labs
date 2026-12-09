#!/usr/bin/env python3
"""Check and calibrate camera ranging with the ball at taped, known distances (ROS 1).

Run on the Pi while perception.launch is running:
    rosrun evader range_check.py

For each distance: put the ball on the floor in view, measure the HORIZONTAL
distance from the floor point directly under the camera lens to the point where
the ball touches the floor, type it in metres, and keep still for ~2 s.
Use 3+ distances spread over 0.5-3.5 m. Press Enter on an empty line to finish.

It prints the range error at every distance and fits
    measured radius = k * ideal radius + radius_bias_px
  * radius_bias_px  -> put into config/evader.yaml (camera_detector/radius_bias_px)
  * k far from 1.0  -> focal length or ball diameter is wrong: recalibrate the camera
                       or re-measure the ball before trusting the bias.
"""
import math
import statistics
import threading

import rospy
import tf2_ros
from sensor_msgs.msg import CameraInfo

from evader import vision
from evader.msg import BallDetection


class RangeCheck:
    def __init__(self):
        self.ball_r = 0.5 * float(rospy.get_param("/evade/ball/diameter", 0.22))
        cfg = rospy.get_param("/evade/camera_detector", {})
        self.bias_now = float(cfg.get("radius_bias_px", 1.0))
        self.hfov = float(cfg.get("fallback_hfov_deg", 60.0))
        self.lock = threading.Lock()
        self.buffer = None
        self.f = None
        self.tf_buffer = tf2_ros.Buffer()
        tf2_ros.TransformListener(self.tf_buffer)
        rospy.Subscriber("/evade/cam_det", BallDetection, self.det_cb, queue_size=50)
        rospy.Subscriber("/camera/camera_info", CameraInfo, self.info_cb, queue_size=1)

    def info_cb(self, info):
        if info.K[0] > 0:
            self.f = 0.5 * (info.K[0] + info.K[4])

    def det_cb(self, det):
        with self.lock:
            if self.buffer is not None:
                self.buffer.append(det)

    def camera_height(self, frame):
        t = self.tf_buffer.lookup_transform(frame, "camera_optical_frame", rospy.Time(0),
                                            rospy.Duration(2.0))
        return t.transform.translation.z

    def collect(self, seconds=2.0):
        with self.lock:
            self.buffer = []
        rospy.sleep(seconds)
        with self.lock:
            samples, self.buffer = self.buffer, None
        return samples

    def run(self):
        cam_z = self.camera_height("base_footprint")
        rospy.sleep(1.0)
        if self.f is None:
            rospy.logwarn("No /camera/camera_info: assuming %.0f deg HFOV at 320 px width", self.hfov)
            self.f = 160.0 / math.tan(math.radians(self.hfov) / 2)
        print("camera height %.3f m, f = %.1f px, ball diameter %.3f m, current radius_bias_px %.2f"
              % (cam_z, self.f, 2 * self.ball_r, self.bias_now))

        rows = []
        while not rospy.is_shutdown():
            text = input("\nhorizontal distance in m (Enter to finish): ").strip()
            if not text:
                break
            try:
                horiz = float(text)
            except ValueError:
                print("not a number")
                continue
            samples = self.collect()
            if len(samples) < 5:
                print("only %d detections in 2 s - is the ball visible? (check /evade/debug_image)"
                      % len(samples))
                continue
            radius = statistics.median(s.radius_px for s in samples)
            rng = statistics.median(s.range for s in samples)
            size = statistics.median(s.range_size for s in samples)
            ground = statistics.median(s.range_ground for s in samples)
            # The detector reports range from the camera's own floor point, same as what we asked for.
            dist3d = math.hypot(horiz, cam_z - self.ball_r)
            rows.append((horiz, dist3d, radius, rng, size, ground))
            print("  %d detections | radius %.2f px (ideal %.2f) | range %.3f m (%+.1f%%) | size %.3f "
                  "| floor %.3f" % (len(samples), radius, vision.expected_radius_px(dist3d, self.ball_r, self.f),
                                    rng, 100 * (rng - horiz) / horiz, size, ground))

        if not rows:
            return
        print("\n%8s %9s %9s %9s %9s" % ("true", "fused", "err %", "size", "floor"))
        for horiz, _, _, rng, size, ground in rows:
            print("%8.3f %9.3f %9.1f %9.3f %9.3f" % (horiz, rng, 100 * (rng - horiz) / horiz, size, ground))
        k, bias = vision.fit_radius_model([r[1] for r in rows], [r[2] for r in rows], self.ball_r, self.f)
        print("\nfit: measured_radius = %.3f * ideal + %.2f px" % (k, bias))
        print("=> set camera_detector/radius_bias_px: %.2f   (currently %.2f)" % (bias, self.bias_now))
        if abs(k - 1.0) > 0.08:
            print("WARNING: scale k=%.2f is far from 1: check the camera calibration (focal length) and "
                  "the ball diameter before trusting the bias." % k)


if __name__ == "__main__":
    rospy.init_node("range_check")
    try:
        RangeCheck().run()
    except (rospy.ROSInterruptException, KeyboardInterrupt, EOFError):
        pass
