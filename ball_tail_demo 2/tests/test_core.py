"""Run with: python3 -m unittest discover -s tests -v"""
import math
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] /
                       "turtlebot_ball_tail" / "scripts"))
from tail_core import Trail, ball_command, mouse_frame, parse_mouse


class GeometryTests(unittest.TestCase):
    def test_rotated_odometry_origin(self):
        pose = mouse_frame((10, 21, math.pi), (10, 20, math.pi/2), 0.45)
        self.assertAlmostEqual(pose[0], 1.45)
        self.assertAlmostEqual(pose[1], 0)
        self.assertAlmostEqual(pose[2], math.pi/2)

    def test_trail_initially_targets_mouse_origin(self):
        self.assertEqual(Trail(0.45).update(0.45, 0), (0.0, 0.0))

    def test_trail_follows_corner_not_offset_from_heading(self):
        trail = Trail(0.5)
        trail.update(1, 0)
        tx, ty = trail.update(1, 0.25)
        self.assertAlmostEqual(tx, 0.75)
        self.assertAlmostEqual(ty, 0)
        tx, ty = trail.update(1, 0.75)
        self.assertAlmostEqual(tx, 1)
        self.assertAlmostEqual(ty, 0.25)

    def test_trail_storage_is_bounded_on_long_straight(self):
        trail = Trail(0.45)
        for i in range(10000):
            tx, ty = trail.update(0.45 + i*0.01, 0)
        self.assertAlmostEqual(tx, 99.99)
        self.assertLess(len(trail.points), 50)

    def test_camera_turn_sign_and_stopping(self):
        self.assertLess(ball_command((0.8, 0.05), 0.05, 0.35, 0.25)[1], 0)
        self.assertGreater(ball_command((-0.8, 0.05), 0.05, 0.35, 0.25)[1], 0)
        self.assertEqual(ball_command((0.8, 0.05), 0.05, 0.35, 0.25)[0], 0)
        self.assertEqual(ball_command((0, 0.25), 0.05, 0.35, 0.25), (0, 0))
        self.assertGreater(ball_command((0, 0.1), 0.05, 0.35, 0.25)[0], 0)


class ProtocolTests(unittest.TestCase):
    def test_valid_packet(self):
        self.assertEqual(parse_mouse(b"mouse,9,10,11,12,1.2,0,0"),
                         (9, 10, 11, 12, (1.2, 0.0, 0.0)))

    def test_invalid_telemetry(self):
        for packet in (b"pose,1,2,3,4,5", b"mouse,1,2,3,4,nan,0,0",
                       b"mouse,1,2,3,4,0,inf,0", b"mouse,0,2,3,4,0,0,0",
                       b"mouse,1,-2,3,4,0,0,0", b"mouse,1,2,3,4,0,0,4",
                       b"mouse,1,2,3,4,0,0,0,extra", b"\xff"):
            with self.subTest(packet=packet), self.assertRaises((ValueError, UnicodeError)):
                parse_mouse(packet)


if __name__ == "__main__":
    unittest.main()
