#!/usr/bin/env python3
"""TurtleBot3 red-ball visual servo + UDP trailing-waypoint sender (ROS Noetic)."""
import math
import secrets
import socket
import threading
import time

import cv2
import numpy as np
import rospy
from cv_bridge import CvBridge, CvBridgeError
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Image, LaserScan
from std_msgs.msg import String
from std_srvs.srv import Trigger, TriggerResponse

from tail_core import Trail, ball_command, mouse_frame, parse_mouse, wrap


class BallTail:
    def __init__(self):
        p = rospy.get_param
        self.mouse_ip = p("~mouse_ip", "192.168.1.60")
        self.mouse_port = int(p("~mouse_port", 5006))
        self.gap = float(p("~start_gap", 0.45))
        self.max_v = float(p("~max_linear", 0.05))
        self.max_w = float(p("~max_angular", 0.35))
        self.stop_ratio = float(p("~stop_diameter_ratio", 0.25))
        self.require_scan = bool(p("~require_scan", True))
        self.front_stop = float(p("~front_stop", 0.35))
        self.all_stop = float(p("~all_round_stop", 0.22))
        self.min_separation = float(p("~min_separation", 0.28))
        self.max_lag = float(p("~max_mouse_target_error", 0.18))
        self.max_duration = float(p("~max_run_seconds", 45.0))
        self.max_path = float(p("~max_path_metres", 2.0))
        self.search_seconds = float(p("~search_seconds", 20.0))
        self.min_area = float(p("~min_ball_area", 120.0))
        self.min_circularity = float(p("~min_circularity", 0.65))
        if not (0.3 <= self.gap <= 2 and 0 < self.max_v <= 0.1 and
                0 < self.max_w <= 0.6 and 0.05 <= self.stop_ratio <= 0.8 and
                0 < self.min_separation < self.gap and 0 < self.max_lag <= 0.5 and
                0 < self.all_stop <= self.front_stop and 0 < self.max_duration <= 120 and
                0 < self.max_path <= 5 and 0 < self.search_seconds <= self.max_duration and
                self.min_area > 0 and 0 < self.min_circularity <= 1):
            raise ValueError("invalid configuration; see demo.yaml")
        socket.inet_aton(self.mouse_ip)  # Require a numeric IPv4 address.
        self.lock = threading.RLock()
        self.bridge = CvBridge()
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("0.0.0.0", int(p("~udp_port", 5005))))
        self.sock.setblocking(False)
        self.cmd_pub = rospy.Publisher(p("~cmd_vel_topic", "/cmd_vel"), Twist, queue_size=1)
        self.state_pub = rospy.Publisher("/mouse/state", String, queue_size=10)
        self.pose_pub = rospy.Publisher("/mouse/pose", PoseStamped, queue_size=1)
        self.status_pub = rospy.Publisher("~status", String, queue_size=1, latch=True)
        self.debug_pub = rospy.Publisher("~debug_image", Image, queue_size=1)
        self.odom = self.mouse = self.ball = None
        self.odom_at = self.image_at = self.scan_at = self.mouse_at = -math.inf
        self.frame = self.child_frame = None
        self.scan_front = self.scan_all = False
        self.armed = False
        self.session = self.seq = 0
        self.pending = False
        self.origin = self.trail = None
        self.last_leader = None
        self.path_length = 0.0
        self.ball_hits = 0
        self.seen_ball = False
        self.last_status = ""
        rospy.Subscriber(p("~image_topic", "/usb_cam/image_raw"), Image,
                         self.on_image, queue_size=1, buff_size=2**24)
        rospy.Subscriber(p("~odom_topic", "/odom"), Odometry, self.on_odom, queue_size=1)
        rospy.Subscriber(p("~scan_topic", "/scan"), LaserScan, self.on_scan, queue_size=1)
        rospy.Service("~arm", Trigger, self.arm)
        rospy.Service("~stop", Trigger, self.stop)
        rospy.on_shutdown(self.shutdown)
        self.status("DISARMED: position robots, then call /ball_tail/arm")

    def status(self, text):
        if text != self.last_status:
            self.last_status = text
            self.status_pub.publish(String(data=text))
            rospy.loginfo(text)

    @staticmethod
    def fresh_header(msg):
        # Receipt time is also checked independently with a monotonic clock.
        if msg.header.stamp.to_sec() == 0:
            return True
        age = (rospy.Time.now() - msg.header.stamp).to_sec()
        return -0.1 <= age <= 0.5

    def on_odom(self, msg):
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        values = (p.x, p.y, q.x, q.y, q.z, q.w)
        if not self.fresh_header(msg) or not all(math.isfinite(v) for v in values):
            return
        norm = math.sqrt(q.x*q.x + q.y*q.y + q.z*q.z + q.w*q.w)
        if norm < 0.9 or norm > 1.1 or not msg.header.frame_id:
            return
        x, y, z, w = q.x/norm, q.y/norm, q.z/norm, q.w/norm
        yaw = math.atan2(2*(w*z + x*y), 1 - 2*(y*y + z*z))
        with self.lock:
            if self.armed and (msg.header.frame_id != self.frame or
                               msg.child_frame_id != self.child_frame):
                self.disarm("odometry frame changed; reposition and rearm")
            self.frame, self.child_frame = msg.header.frame_id, msg.child_frame_id
            self.odom, self.odom_at = (p.x, p.y, yaw), time.monotonic()

    def on_scan(self, msg):
        if not self.fresh_header(msg) or not math.isfinite(msg.angle_increment) or msg.angle_increment == 0:
            return
        all_values, front_values = [], []
        for i, r in enumerate(msg.ranges):
            a = wrap(msg.angle_min + i * msg.angle_increment)
            valid = (math.isinf(r) and r > 0) or (math.isfinite(r) and msg.range_min <= r <= msg.range_max and r > 0)
            all_values.append((valid, r))
            if abs(a) <= math.radians(35):
                front_values.append((valid, r))

        def clear(samples, distance):
            # Invalid/zero readings are unknown, not free space. Isolated NaNs tolerated.
            good = [r for ok, r in samples if ok]
            return bool(good) and len(good) >= 0.5 * len(samples) and min(good) > distance

        with self.lock:
            self.scan_all = clear(all_values, self.all_stop)
            self.scan_front = clear(front_values, self.front_stop)
            self.scan_at = time.monotonic()

    def on_image(self, msg):
        received = time.monotonic()
        if not self.fresh_header(msg):
            return
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, "bgr8")
            # Keep processing bounded on the Pi; thresholds refer to this resized image.
            scale = min(1.0, 640.0 / frame.shape[1])
            frame = cv2.resize(frame, None, fx=scale, fy=scale)
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            mask = cv2.inRange(hsv, (0, 110, 70), (10, 255, 255))
            mask |= cv2.inRange(hsv, (170, 110, 70), (179, 255, 255))
            kernel = np.ones((5, 5), np.uint8)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
            candidates = []
            for contour in contours:
                area = cv2.contourArea(contour)
                perimeter = cv2.arcLength(contour, True)
                if area < self.min_area or perimeter <= 0:
                    continue
                if 4 * math.pi * area / (perimeter * perimeter) < self.min_circularity:
                    continue
                (cx, cy), radius = cv2.minEnclosingCircle(contour)
                candidates.append((area, cx, cy, radius))
            ball = None
            if candidates:
                _, cx, cy, radius = max(candidates)
                width = frame.shape[1]
                ball = ((cx - width / 2.0) / (width / 2.0), 2 * radius / width)
                cv2.circle(frame, (int(cx), int(cy)), int(radius), (0, 255, 0), 2)
            with self.lock:
                if received > self.image_at:
                    self.ball, self.image_at = ball, received
                    self.ball_hits = self.ball_hits + 1 if ball else 0
            if self.debug_pub.get_num_connections():
                debug = self.bridge.cv2_to_imgmsg(frame, "bgr8")
                debug.header = msg.header
                self.debug_pub.publish(debug)
        except (CvBridgeError, cv2.error, ValueError, ZeroDivisionError) as exc:
            rospy.logwarn_throttle(2, "camera conversion failed: %s", exc)

    def send(self, packet):
        try:
            self.sock.sendto(packet.encode("ascii"), (self.mouse_ip, self.mouse_port))
        except OSError as exc:
            rospy.logwarn_throttle(2, "UDP send failed: %s", exc)

    def receive(self):
        # A bounded drain prevents packet floods starving the control watchdog.
        for _ in range(32):
            try:
                data, addr = self.sock.recvfrom(512)
            except BlockingIOError:
                break
            if addr != (self.mouse_ip, self.mouse_port):
                continue
            try:
                packet = parse_mouse(data)
            except (ValueError, UnicodeError):
                continue
            boot, counter, session, ack, pose = packet
            if self.mouse and boot == self.mouse[0] and counter <= self.mouse[1]:
                continue
            if self.armed and boot != self.arm_boot:
                self.disarm("mouse restarted; reposition and rearm")
            self.mouse, self.mouse_at = packet, time.monotonic()
            self.state_pub.publish(String(data=data.decode("ascii")))
            # Only publish poses after the shared frame has been established.
            if self.armed and session == self.session:
                ps = PoseStamped()
                ps.header.stamp = rospy.Time.now()
                ps.header.frame_id = "mouse_start"
                ps.pose.position.x, ps.pose.position.y = pose[:2]
                ps.pose.orientation.z = math.sin(pose[2] / 2)
                ps.pose.orientation.w = math.cos(pose[2] / 2)
                self.pose_pub.publish(ps)

    def unavailable(self, now):
        for name, stamp, timeout in (("odometry", self.odom_at, 0.5),
                                     ("camera", self.image_at, 0.5),
                                     ("mouse telemetry", self.mouse_at, 0.6)):
            if now - stamp > timeout:
                return name + " missing/stale"
        if self.require_scan and now - self.scan_at > 0.5:
            return "laser scan missing/stale"
        return None

    def arm(self, _request):
        with self.lock:
            now = time.monotonic()
            if self.armed:
                return TriggerResponse(False, "Already armed; stop before repositioning")
            reason = self.unavailable(now)
            if reason:
                return TriggerResponse(False, reason)
            if self.mouse[2] != 0:
                return TriggerResponse(False, "Wait for mouse stop acknowledgement, then retry")
            if self.require_scan and not self.scan_all:
                return TriggerResponse(False, "Obstacle/unknown scan inside all_round_stop")
            self.origin = self.odom
            self.trail = Trail(self.gap)
            self.session = secrets.randbelow(0xfffffffe) + 1
            self.seq = 0
            self.arm_boot = self.mouse[0]
            self.armed = self.pending = True
            self.arm_at = now
            self.seen_ball = False
            self.path_length = 0.0
            self.last_leader = (self.gap, 0.0, 0.0)
            self.last_leader_at = now
            self.status("ARMING: waiting for mouse frame reset acknowledgement")
            return TriggerResponse(True, "Arming; measured start_gap and parallel headings are required")

    def disarm(self, reason):
        self.armed = False
        self.cmd_pub.publish(Twist())
        if self.mouse:
            self.send("stop,%d" % self.mouse[0])
        self.status("STOPPED: " + reason)

    def stop(self, _request):
        with self.lock:
            self.disarm("requested; reposition both robots before rearming")
        return TriggerResponse(True, "Stop sent to both robots")

    def tick(self):
        with self.lock:
            self.receive()
            now = time.monotonic()
            if not self.armed:
                self.cmd_pub.publish(Twist())
                if self.mouse:
                    self.send("stop,%d" % self.mouse[0])
                return
            reason = self.unavailable(now)
            if reason:
                self.disarm(reason)
                return
            if now - self.arm_at > self.max_duration:
                self.disarm("prototype time limit reached")
                return
            if self.pending:
                if self.mouse[2] == self.session:
                    self.pending = False
                elif now - self.arm_at > 3:
                    self.disarm("mouse reset handshake failed")
                    return
                else:
                    self.cmd_pub.publish(Twist())
                    self.send("reset,%d,%d" % (self.arm_boot, self.session))
                    return
            if self.mouse[2] != self.session:
                self.disarm("mouse watchdog/session reset; reposition and rearm")
                return
            leader = mouse_frame(self.odom, self.origin, self.gap)
            step = math.hypot(leader[0] - self.last_leader[0], leader[1] - self.last_leader[1])
            dt = max(0.001, now - self.last_leader_at)
            if step > 0.04 + 0.25 * dt or abs(wrap(leader[2] - self.last_leader[2])) > 0.15 + dt:
                self.disarm("odometry discontinuity or unexpected movement")
                return
            self.path_length += step
            self.last_leader, self.last_leader_at = leader, now
            if self.path_length > self.max_path:
                self.disarm("prototype path length limit reached")
                return
            target = self.trail.update(*leader[:2])
            mouse = self.mouse[4]
            if math.hypot(leader[0] - mouse[0], leader[1] - mouse[1]) < self.min_separation:
                self.disarm("estimated robot separation too small")
                return
            if self.require_scan and not self.scan_all:
                self.disarm("nearby obstacle or insufficient scan coverage")
                return
            if self.ball is None or self.ball_hits < 3:
                if self.seen_ball:
                    self.disarm("ball lost; inspect and reposition before rearming")
                    return
                if now - self.arm_at > self.search_seconds:
                    self.disarm("ball search timed out")
                    return
                v, w = 0.0, min(0.25, self.max_w)
                label = "SEARCHING: turning in place"
            else:
                self.seen_ball = True
                v, w = ball_command(self.ball, self.max_v, self.max_w, self.stop_ratio)
                label = "TRACKING: following red ball"
                if self.ball[1] >= self.stop_ratio:
                    self.disarm("ball reached apparent-size threshold")
                    return
            if v > 0 and self.require_scan and not self.scan_front:
                self.disarm("obstacle/unknown readings ahead")
                return
            if math.hypot(target[0] - mouse[0], target[1] - mouse[1]) > self.max_lag:
                v, w = 0.0, 0.0
                label = "WAITING: mouse catching up to trailing waypoint"
            self.seq += 1
            if self.seq > 0xffffffff:
                self.disarm("sequence limit reached")
                return
            # Send leader position AND target in the same mouse_start frame.
            self.send("target,%d,%d,%d,%.5f,%.5f,%.5f,%.5f,%.5f" %
                      ((self.arm_boot, self.session, self.seq) + leader + target))
            cmd = Twist()
            cmd.linear.x, cmd.angular.z = v, w
            self.cmd_pub.publish(cmd)
            self.status(label)

    def shutdown(self):
        with self.lock:
            self.armed = False
            for _ in range(3):
                self.cmd_pub.publish(Twist())
                if self.mouse:
                    self.send("stop,%d" % self.mouse[0])
            self.sock.close()


def main():
    rospy.init_node("ball_tail")
    node = BallTail()
    try:
        # Wall time keeps loss-of-input checks alive even if ROS simulated time pauses.
        while not rospy.is_shutdown():
            node.tick()
            time.sleep(0.05)
    finally:
        if not rospy.is_shutdown():
            node.shutdown()


if __name__ == "__main__":
    main()
