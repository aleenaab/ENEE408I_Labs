"""ROS API stand-ins exercise the real controller, not ROS transport or OpenCV."""
import pathlib
import sys
import types
import unittest
from unittest.mock import patch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] /
                       "turtlebot_ball_tail" / "scripts"))


class Message:
    def __init__(self, *args, **kwargs):
        self.args = args
        self.__dict__.update(kwargs)


class Twist:
    def __init__(self):
        self.linear = types.SimpleNamespace(x=0.0)
        self.angular = types.SimpleNamespace(z=0.0)


class Publisher:
    def __init__(self, *args, **kwargs):
        self.messages = []

    def publish(self, msg):
        self.messages.append(msg)


class FakeSocket:
    def __init__(self, *args):
        self.sent = []

    def bind(self, addr):
        pass

    def setblocking(self, flag):
        pass

    def sendto(self, data, addr):
        self.sent.append(data.decode("ascii"))

    def recvfrom(self, size):
        raise BlockingIOError()


def noop(*args, **kwargs):
    pass


# Import the production adapter with only its external runtime dependencies mocked.
mods = {}
for name in ("rospy", "cv2", "numpy", "cv_bridge", "geometry_msgs.msg",
             "nav_msgs.msg", "sensor_msgs.msg", "std_msgs.msg", "std_srvs.srv"):
    mods[name] = types.ModuleType(name)
mods["rospy"].get_param = lambda key, default: default
mods["rospy"].Publisher = Publisher
for name in ("Subscriber", "Service", "on_shutdown", "loginfo", "logwarn_throttle"):
    setattr(mods["rospy"], name, noop)
mods["cv_bridge"].CvBridge = Message
mods["cv_bridge"].CvBridgeError = RuntimeError
mods["geometry_msgs.msg"].Twist = Twist
for module, names in (("geometry_msgs.msg", ["PoseStamped"]),
                      ("nav_msgs.msg", ["Odometry"]),
                      ("sensor_msgs.msg", ["Image", "LaserScan"]),
                      ("std_msgs.msg", ["String"]),
                      ("std_srvs.srv", ["Trigger", "TriggerResponse"])):
    for name in names:
        setattr(mods[module], name, Message)
with patch.dict(sys.modules, mods):
    import ball_tail


class RosControlTests(unittest.TestCase):
    def setUp(self):
        self.clock = patch.object(ball_tail.time, "monotonic", return_value=100.0)
        self.clock.start()
        self.addCleanup(self.clock.stop)
        with patch.object(ball_tail.socket, "socket", FakeSocket):
            self.node = ball_tail.BallTail()
        n = self.node
        n.odom = (10.0, 20.0, 0.0)
        n.mouse = (42, 1, 0, 0, (0.0, 0.0, 0.0))
        n.odom_at = n.mouse_at = n.image_at = n.scan_at = 100.0
        n.scan_front = n.scan_all = True
        n.ball = (0.0, 0.08)
        n.ball_hits = 3

    def activate(self):
        n = self.node
        self.assertTrue(n.arm(None).args[0])
        n.tick()
        self.assertTrue(n.sock.sent[-1].startswith("reset,42,"))
        self.assertEqual(n.cmd_pub.messages[-1].linear.x, 0)
        n.mouse = (42, 2, n.session, 0, (0, 0, 0))
        n.tick()
        self.assertTrue(n.armed)
        self.assertTrue(n.sock.sent[-1].startswith("target,42,"))

    def test_reset_before_movement_and_shared_frame(self):
        self.activate()
        packet = self.node.sock.sent[-1].split(",")
        self.assertEqual(tuple(float(x) for x in packet[4:]), (0.45, 0, 0, 0, 0))
        self.assertGreater(self.node.cmd_pub.messages[-1].linear.x, 0)

    def test_each_required_stale_input_stops_both_robots(self):
        for attr in ("odom_at", "mouse_at", "image_at", "scan_at"):
            with self.subTest(attr=attr):
                n = self.node
                n.armed = False
                n.mouse = (42, 1, 0, 0, (0, 0, 0))
                self.activate()
                setattr(n, attr, 98.0)
                n.tick()
                self.assertFalse(n.armed)
                self.assertEqual(n.sock.sent[-1], "stop,42")
                self.assertEqual(n.cmd_pub.messages[-1].linear.x, 0)
                setattr(n, attr, 100.0)

    def test_ball_loss_latches_stop(self):
        self.activate()
        self.node.ball = None
        self.node.tick()
        self.assertFalse(self.node.armed)
        self.assertIn("ball lost", self.node.last_status)

    def test_ball_size_stops(self):
        self.activate()
        self.node.ball = (0, 0.3)
        self.node.tick()
        self.assertFalse(self.node.armed)

    def test_front_obstacle_stops(self):
        self.activate()
        self.node.scan_front = False
        self.node.tick()
        self.assertFalse(self.node.armed)

    def test_session_loss_stops_leader(self):
        self.activate()
        self.node.mouse = (42, 3, 0, 1, (0, 0, 0))
        self.node.tick()
        self.assertFalse(self.node.armed)

    def test_odometry_jump_is_not_a_target(self):
        self.activate()
        self.node.odom = (100, 20, 0)
        self.node.tick()
        self.assertFalse(self.node.armed)

    def test_lagging_mouse_holds_leader(self):
        self.activate()
        # Build 0.2m of valid small steps; let the simulated mouse stay still.
        for i in range(1, 21):
            self.node.odom = (10 + i * 0.01, 20, 0)
            self.node.tick()
        self.assertTrue(self.node.armed)
        self.assertEqual(self.node.cmd_pub.messages[-1].linear.x, 0)
        self.assertIn("catching up", self.node.last_status)

    def test_scan_does_not_treat_zeros_as_clear(self):
        with patch.object(ball_tail.BallTail, "fresh_header", return_value=True):
            msg = types.SimpleNamespace(angle_min=-0.1, angle_increment=0.1,
                                        range_min=0.1, range_max=3, ranges=[0, 0, 0])
            self.node.on_scan(msg)
            self.assertFalse(self.node.scan_all)
            self.assertFalse(self.node.scan_front)
            msg.ranges = [float("inf")] * 3
            self.node.on_scan(msg)
            self.assertTrue(self.node.scan_front)


if __name__ == "__main__":
    unittest.main()
