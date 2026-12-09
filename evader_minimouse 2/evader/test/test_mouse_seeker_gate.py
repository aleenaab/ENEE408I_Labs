"""Exercise the modified ROS seeker's permission gate with ROS API stand-ins."""
import importlib
import math
import threading
import types
import unittest
from unittest.mock import patch
import numpy as np
from test_mouse_bridge import mods, Message, Publisher

rosmods = {k: v for k, v in mods.items() if k not in ('numpy', 'cv2', 'cv_bridge')}
rosmods['tf2_ros'] = types.ModuleType('tf2_ros')
rosmods['evader.msg'] = types.ModuleType('evader.msg')
rosmods['evader.msg'].BallDetection = Message
rosmods['geometry_msgs.msg'].PointStamped = Message
rosmods['rospy'].get_time = lambda: 100.0
rosmods['rospy'].logwarn = lambda *a: None
with patch.dict('sys.modules', rosmods):
    wrapper = importlib.import_module('ball_seeker')

class GateTests(unittest.TestCase):
    def node(self):
        n = wrapper.BallSeekerNode.__new__(wrapper.BallSeekerNode)
        n.seeker = wrapper.seeker.BallSeeker()
        n.enabled, n.started, n.start_delay = True, 0.0, 0.0
        n.mouse_follow, n.mouse_permit, n.mouse_permit_at = True, False, -math.inf
        n.lock = threading.Lock()
        n.detections = []
        n.scan_base, n.scan_time, n.use_scan = np.empty((0, 2)), 100.0, False
        n.pose, n.pose_time, n.vel = (0, 0, 0), 100.0, (0, 0)
        n.enabled_pub = Publisher()
        n.cmd_pub, n.state_pub, n.arrived_pub = Publisher(), Publisher(), Publisher()
        n.was_enabled, n.last_state, n.last_log = False, None, {}
        n.beep, n.sound_pub = False, None
        return n

    @patch.object(wrapper.time, 'monotonic', return_value=100.0)
    def test_missing_fresh_and_expired_permission(self, clock):
        n = self.node()
        n.tick(None)
        self.assertEqual(n.cmd_pub.messages[-1].angular.z, 0)
        self.assertTrue(n.enabled_pub.messages[-1].data)
        n.mouse_permit, n.mouse_permit_at = True, 100.0
        n.tick(None)
        self.assertGreater(n.cmd_pub.messages[-1].angular.z, 0)
        n.mouse_permit_at = 99.0
        n.tick(None)
        self.assertEqual(n.cmd_pub.messages[-1].angular.z, 0)
        self.assertEqual(n.cmd_pub.messages[-1].linear.x, 0)

    def test_standalone_mode_does_not_need_mouse(self):
        n = self.node()
        n.mouse_follow = False
        n.tick(None)
        self.assertGreater(n.cmd_pub.messages[-1].angular.z, 0)

    def test_manual_pause_reports_disabled_and_zero(self):
        n = self.node()
        n.enabled = False
        n.tick(None)
        self.assertFalse(n.enabled_pub.messages[-1].data)
        self.assertEqual(n.cmd_pub.messages[-1].linear.x, 0)
        self.assertEqual(n.cmd_pub.messages[-1].angular.z, 0)
