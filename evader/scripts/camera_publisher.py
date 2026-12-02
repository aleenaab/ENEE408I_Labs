#!/usr/bin/env python3
"""Publish a USB webcam as /camera/image_raw + /camera/camera_info (ROS 1).

Evolved from Lab 4/camera_publisher.py. Changes for ball tracking:
  * 320x240 @ 30 fps MJPG by default (fast updates, cheap to process on the Pi 4)
  * 1-frame driver buffer so we always publish the newest frame
  * optional v4l2 controls (e.g. fixed short exposure to avoid motion blur)
  * publishes CameraInfo from a calibration yaml so the detector gets real intrinsics
  * frames are paced by the camera itself, no extra sleep that would add lag

Params (private):
  ~device           int index or /dev/videoN path        (0)
  ~width, ~height   capture size                         (320, 240)
  ~fps              requested frame rate                 (30)
  ~fourcc           pixel format, "" to leave default    ("MJPG")
  ~v4l2_controls    "name=value,name=value" applied with v4l2-ctl, "" to skip
                    list yours with:  v4l2-ctl -d /dev/video0 --list-ctrls
  ~camera_info_url  path to an ost.yaml calibration file ("")
  ~frame_id         ("camera_optical_frame")
  ~latency          seconds subtracted from the stamp to approximate capture time (0.0)
"""
import os
import shutil
import subprocess

import cv2
import rospy
import yaml
from cv_bridge import CvBridge
from sensor_msgs.msg import CameraInfo, Image


def load_camera_info(path, frame_id):
    if not path:
        return None
    path = os.path.expanduser(path.replace("file://", ""))
    if not os.path.isfile(path):
        rospy.logwarn("Camera calibration file not found: %s", path)
        return None
    with open(path) as handle:
        calib = yaml.safe_load(handle)
    info = CameraInfo()
    info.header.frame_id = frame_id
    info.width = int(calib["image_width"])
    info.height = int(calib["image_height"])
    info.distortion_model = calib.get("distortion_model", "plumb_bob")
    info.D = list(calib["distortion_coefficients"]["data"])
    info.K = list(calib["camera_matrix"]["data"])
    info.R = list(calib.get("rectification_matrix", {}).get("data", [1, 0, 0, 0, 1, 0, 0, 0, 1]))
    info.P = list(calib.get("projection_matrix", {}).get(
        "data", info.K[0:3] + [0.0] + info.K[3:6] + [0.0] + info.K[6:9] + [0.0]))
    return info


def apply_v4l2_controls(device, controls):
    if not controls:
        return
    if shutil.which("v4l2-ctl") is None:
        rospy.logwarn("v4l2-ctl not installed (sudo apt install v4l-utils); skipping controls")
        return
    dev = device if isinstance(device, str) else "/dev/video%d" % device
    args = ["v4l2-ctl", "-d", dev]
    for item in controls.split(","):
        item = item.strip()
        if item:
            args += ["-c", item]
    result = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            universal_newlines=True)
    if result.returncode != 0:
        rospy.logwarn("v4l2-ctl failed (%s): %s", " ".join(args), result.stderr.strip())
    else:
        rospy.loginfo("Applied v4l2 controls: %s", controls)


def main():
    rospy.init_node("camera_publisher")
    device = rospy.get_param("~device", 0)
    if isinstance(device, str) and device.isdigit():
        device = int(device)
    width = int(rospy.get_param("~width", 320))
    height = int(rospy.get_param("~height", 240))
    fps = float(rospy.get_param("~fps", 30.0))
    fourcc = str(rospy.get_param("~fourcc", "MJPG"))
    controls = str(rospy.get_param("~v4l2_controls", ""))
    frame_id = rospy.get_param("~frame_id", "camera_optical_frame")
    latency = rospy.Duration.from_sec(float(rospy.get_param("~latency", 0.0)))
    info = load_camera_info(rospy.get_param("~camera_info_url", ""), frame_id)

    capture = cv2.VideoCapture(device, cv2.CAP_V4L2)
    if not capture.isOpened():
        capture = cv2.VideoCapture(device)   # fall back to any backend
    if not capture.isOpened():
        raise RuntimeError("Cannot open camera %r (check `ls /dev/video*` and permissions)" % device)

    try:
        if len(fourcc) == 4:
            capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        capture.set(cv2.CAP_PROP_FPS, fps)
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        apply_v4l2_controls(device, controls)

        actual = (int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
                  int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                  capture.get(cv2.CAP_PROP_FPS))
        rospy.loginfo("Camera %r opened at %dx%d, %.1f fps", device, *actual)
        if info is None:
            rospy.logwarn("No calibration loaded: the detector will guess intrinsics from its FOV param")
        elif (info.width, info.height) != actual[:2]:
            rospy.logwarn("Calibration is %dx%d but camera gives %dx%d; the detector will rescale it, "
                          "but recalibrating at this size is better", info.width, info.height, *actual[:2])

        bridge = CvBridge()
        image_pub = rospy.Publisher("camera/image_raw", Image, queue_size=1)
        info_pub = rospy.Publisher("camera/camera_info", CameraInfo, queue_size=1)

        failures = 0
        count = 0
        window_start = rospy.get_time()
        while not rospy.is_shutdown():
            ok, frame = capture.read()           # blocks until the camera delivers a frame
            stamp = rospy.Time.now() - latency
            if not ok or frame is None:
                failures += 1
                rospy.logwarn_throttle(2.0, "Camera opened but no frame was received")
                if failures >= 30:
                    raise RuntimeError("Camera failed to provide 30 consecutive frames")
                rospy.sleep(0.05)
                continue
            failures = 0

            msg = bridge.cv2_to_imgmsg(frame, encoding="bgr8")
            msg.header.stamp = stamp
            msg.header.frame_id = frame_id
            image_pub.publish(msg)
            if info is not None:
                info.header.stamp = stamp
                info_pub.publish(info)

            count += 1
            now = rospy.get_time()
            if now - window_start >= 5.0:
                rospy.loginfo("camera: %.1f fps (%dx%d)", count / (now - window_start),
                              msg.width, msg.height)
                count = 0
                window_start = now
    finally:
        capture.release()


if __name__ == "__main__":
    try:
        main()
    except (rospy.ROSInterruptException, KeyboardInterrupt):
        pass
    except Exception as error:
        rospy.logfatal("Camera publisher stopped: %s", error)
        raise SystemExit(1)
