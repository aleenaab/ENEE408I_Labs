#!/usr/bin/env python3
"""UDP -> ROS bridge for the micromouse robots (ROS 1 Noetic).

Listens for text packets from the mice and republishes them:
  /mouse/state   (std_msgs/String)  every packet, raw text, e.g. "state,random,12345,turn,90"
  /mouse/pose    (geometry_msgs/PoseStamped)  from "pose,<id>,<ms>,<x>,<y>,<theta>" packets.
                 frame_id is "mouse_start": the mouse's own start frame, NOT the TurtleBot's map/odom.
  /evade/enable  (std_msgs/Bool)    True on a "go" packet, only if ~arm_on_go:=true

Run on the TurtleBot's Pi:
  rosrun evader mouse_bridge.py
  rosrun evader mouse_bridge.py _arm_on_go:=true     # lets "go" arm the evader
"""
import socket
import rospy
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import Bool, String
import math


def main():
    rospy.init_node("mouse_bridge")
    port = rospy.get_param("~port", 5005)
    arm_on_go = rospy.get_param("~arm_on_go", False)

    state_pub = rospy.Publisher("/mouse/state", String, queue_size=50)
    enable_pub = rospy.Publisher("/evade/enable", Bool, queue_size=1)
    pose_pub = rospy.Publisher("/mouse/pose", PoseStamped, queue_size=10)

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("0.0.0.0", port))
    sock.settimeout(0.5)  # so Ctrl+C / shutdown is noticed
    rospy.loginfo("mouse_bridge listening on UDP %d (arm_on_go=%s)", port, arm_on_go)

    while not rospy.is_shutdown():
        try:
            data, addr = sock.recvfrom(256)
        except socket.timeout:
            continue
        msg = data.decode("utf-8", errors="replace").strip()
        rospy.loginfo("from %s: %s", addr[0], msg)
        state_pub.publish(String(data=msg))
        if msg.startswith("pose,"):
            try:
                _, _id, _ms, x, y, th = msg.split(",")
                ps = PoseStamped()
                ps.header.stamp = rospy.Time.now()   # arrival time, not the mouse's clock
                ps.header.frame_id = "mouse_start"
                ps.pose.position.x = float(x)
                ps.pose.position.y = float(y)
                ps.pose.orientation.z = math.sin(float(th) / 2.0)
                ps.pose.orientation.w = math.cos(float(th) / 2.0)
                pose_pub.publish(ps)
            except ValueError:
                rospy.logwarn("bad pose packet: %s", msg)
        if arm_on_go and msg.startswith("go,"):
            enable_pub.publish(Bool(data=True))


if __name__ == "__main__":
    main()
