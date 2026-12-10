#!/usr/bin/env python3
"""TurtleBot side of "the micromouse follows the TurtleBot" (ROS 1). Logic: src/evader/mouse_link.py.

20 times a second it tells the mouse (UDP) the TurtleBot's moves from its odometry: how far it has
driven and which way it faces. The mouse replays them `gap` m of travel later. This node also passes
the seeker's driving commands on to the base, slowed or held when the mouse falls behind or goes quiet. It is the ONLY /cmd_vel publisher in this mode:
the seeker publishes to /mouse_follow/cmd_in instead (seek_mouse.launch sets that up).

Subscribes:  /mouse_follow/cmd_in (Twist, the seeker's commands), /odom,
             /mouse_follow/arm, /mouse_follow/stop (std_msgs/Empty)
Publishes:   /cmd_vel, /mouse_follow/status (String, latched), /mouse/pose (PoseStamped, odom frame),
             /mouse_follow/separation (Float32, m, TurtleBot-to-mouse distance along the track)
UDP:         listens on udp_port (5005) for the mouse's telemetry, sends to mouse_ip:mouse_port (5006)

Start a run (both robots in formation: mouse `gap` m straight behind, same heading):
    rostopic pub -1 /mouse_follow/arm std_msgs/Empty      (automatic once at startup if auto_arm)
Stop both:
    rostopic pub -1 /mouse_follow/stop std_msgs/Empty
"""
import math
import socket
import threading
import time

import rospy
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import Odometry
from std_msgs.msg import Empty, Float32, String

from evader.mouse_link import STATE_NAMES, FollowLink, LinkParams, parse_telemetry, start_to_odom


def yaw_of(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class MouseLeaderNode:
    def __init__(self):
        g = rospy.get_param
        self.link = FollowLink(LinkParams.from_dict(g("~", {})))
        self.mouse_ip = str(g("~mouse_ip", "auto")).strip()
        self.mouse_port = int(g("~mouse_port", 5006))
        self.auto_arm = bool(g("~auto_arm", True))
        self.auto_armed = False
        if self.mouse_ip != "auto":
            socket.inet_aton(self.mouse_ip)                  # must be a numeric IPv4 address
        self.mouse_addr = None if self.mouse_ip == "auto" else (self.mouse_ip, self.mouse_port)

        self.lock = threading.Lock()
        self.odom = self.odom_frame = None
        self.odom_at = -math.inf
        self.leader_v = 0.0
        self.cmd, self.cmd_at = None, -math.inf
        self.arm_request = self.stop_request = False
        self.last_status = None
        self.warned_ips = set()

        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("0.0.0.0", int(g("~udp_port", 5005))))
        self.sock.setblocking(False)

        self.cmd_pub = rospy.Publisher("/cmd_vel", Twist, queue_size=1)
        self.status_pub = rospy.Publisher("/mouse_follow/status", String, queue_size=1, latch=True)
        self.pose_pub = rospy.Publisher("/mouse/pose", PoseStamped, queue_size=1)
        self.sep_pub = rospy.Publisher("/mouse_follow/separation", Float32, queue_size=1)
        rospy.Subscriber("/mouse_follow/cmd_in", Twist, self.cmd_cb, queue_size=1)
        rospy.Subscriber("/odom", Odometry, self.odom_cb, queue_size=1)
        rospy.Subscriber("/mouse_follow/arm", Empty, lambda _m: self._request("arm"), queue_size=1)
        rospy.Subscriber("/mouse_follow/stop", Empty, lambda _m: self._request("stop"), queue_size=1)
        rospy.on_shutdown(self.shutdown)
        p = self.link.p
        rospy.loginfo("mouse_leader: gap %.2f m, TurtleBot capped at %.2f m/s, mouse %s, auto_arm=%s",
                      p.gap, p.max_linear, self.mouse_ip, self.auto_arm)

    # ---- inputs
    def cmd_cb(self, msg):
        with self.lock:
            if math.isfinite(msg.linear.x) and math.isfinite(msg.angular.z):
                self.cmd, self.cmd_at = (msg.linear.x, msg.angular.z), time.monotonic()

    def odom_cb(self, msg):
        p = msg.pose.pose
        with self.lock:
            self.odom = (p.position.x, p.position.y, yaw_of(p.orientation))
            self.odom_frame = msg.header.frame_id or "odom"
            self.leader_v = msg.twist.twist.linear.x
            self.odom_at = time.monotonic()

    def _request(self, what):
        with self.lock:
            if what == "arm":
                self.arm_request = True
            else:
                self.stop_request = True

    def receive(self, now):
        for _ in range(32):                                  # bounded drain
            try:
                data, addr = self.sock.recvfrom(512)
            except (BlockingIOError, InterruptedError):
                return
            except OSError as error:
                rospy.logwarn_throttle(5.0, "mouse_leader: UDP receive failed: %s", error)
                return
            try:
                t = parse_telemetry(data)
            except (ValueError, UnicodeError):
                continue
            if self.mouse_ip != "auto" and addr[0] != self.mouse_ip:
                if addr[0] not in self.warned_ips:
                    self.warned_ips.add(addr[0])
                    rospy.logwarn("mouse_leader: telemetry from %s ignored (mouse_ip is %s; use mouse_ip:=auto "
                                  "or the right address)", addr[0], self.mouse_ip)
                continue
            if self.mouse_addr != (addr[0], self.mouse_port):
                rospy.loginfo("mouse_leader: mouse found at %s", addr[0])
            self.mouse_addr = (addr[0], self.mouse_port)
            self.link.on_telemetry(t, now)

    def send(self, packet):
        if self.mouse_addr is None:
            return
        try:
            self.sock.sendto(packet.encode("ascii"), self.mouse_addr)
        except OSError as error:
            rospy.logwarn_throttle(2.0, "mouse_leader: UDP send failed: %s", error)

    # ---- 20 Hz
    def tick(self):
        now = time.monotonic()
        with self.lock:
            odom, odom_at, leader_v = self.odom, self.odom_at, self.leader_v
            cmd, cmd_at = self.cmd, self.cmd_at
            arm, stop = self.arm_request, self.stop_request
            self.arm_request = self.stop_request = False
        self.receive(now)
        if stop:
            self.link.stop("stop requested; put both robots back in formation, then arm")
        fresh_odom = odom if now - odom_at <= self.link.p.odom_timeout else None
        if arm or (self.auto_arm and not self.auto_armed and not self.link.armed and
                   self.link.mouse is not None and fresh_odom is not None):
            ok, msg = self.link.arm(now, fresh_odom)
            self.auto_armed = self.auto_armed or ok
            (rospy.loginfo if ok else rospy.logwarn)("mouse_leader: arm: %s", msg)
        out = self.link.tick(now, odom, odom_at, leader_v, cmd, cmd_at)
        for packet in out.packets:
            self.send(packet)
        twist = Twist()
        twist.linear.x, twist.angular.z = out.v, out.w
        self.cmd_pub.publish(twist)
        for event in out.events:
            rospy.logwarn("mouse_leader: %s", event) if event.startswith("run stopped") else \
                rospy.loginfo("mouse_leader: %s", event)
        if out.status != self.last_status:
            self.last_status = out.status
            self.status_pub.publish(String(out.status))
            rospy.loginfo("mouse_leader: %s", out.status)
        m = self.link.mouse
        if self.link.armed and m is not None and m.session == self.link.session:
            x, y, yaw = start_to_odom((m.x, m.y, m.yaw), self.link.origin, self.link.p.gap)
            ps = PoseStamped()
            ps.header.stamp = rospy.Time.now()
            ps.header.frame_id = self.odom_frame or "odom"
            ps.pose.position.x, ps.pose.position.y = x, y
            ps.pose.orientation.z, ps.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
            self.pose_pub.publish(ps)
            if math.isfinite(out.separation):
                self.sep_pub.publish(Float32(out.separation))
            rospy.loginfo_throttle(5.0, "mouse_leader: TurtleBot drove %.2f m; mouse %s, %.2f m behind it "
                                   "(%.0f cm behind its place)", out.s - self.link.p.gap, STATE_NAMES[m.state],
                                   out.separation, 100 * out.lag)

    def spin(self):
        while not rospy.is_shutdown():                       # wall clock: keeps the watchdogs honest
            started = time.monotonic()
            try:
                self.tick()
            except Exception as error:                       # never leave the base driving on a crash
                rospy.logerr_throttle(1.0, "mouse_leader: tick failed: %r", error)
                self.cmd_pub.publish(Twist())
            time.sleep(max(0.0, 0.05 - (time.monotonic() - started)))

    def shutdown(self):
        self.link.stop("shutting down")
        for _ in range(3):
            try:
                self.cmd_pub.publish(Twist())
            except rospy.ROSException:
                pass
            if self.link.mouse is not None:
                self.send("stop,%d" % self.link.mouse.boot)
            time.sleep(0.03)


if __name__ == "__main__":
    rospy.init_node("mouse_follow")
    MouseLeaderNode().spin()
