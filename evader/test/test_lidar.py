#!/usr/bin/env python3
"""Unit tests for evader.lidar on synthetic ray-cast scans. No ROS needed.

Run:  python3 evader/test/test_lidar.py
"""
import math
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from evader import lidar  # noqa: E402

N_BEAMS = 360
INC = 2 * math.pi / N_BEAMS
BALL_R = 0.11
ROOM = (-1.5, 2.0, -1.2, 1.8)        # xmin, xmax, ymin, ymax walls (odom)
RNG = np.random.default_rng(0)


def raycast(pose, circles=(), room=ROOM, noise=0.01, max_range=3.5):
    """LaserScan-like ranges (angle_min = 0, 1 deg steps) from sensor pose (x, y, yaw) in odom."""
    x, y, yaw = pose
    ranges = np.full(N_BEAMS, np.inf)
    for i in range(N_BEAMS):
        a = yaw + i * INC
        dx, dy = math.cos(a), math.sin(a)
        best = np.inf
        xmin, xmax, ymin, ymax = room
        for t in ((xmax - x) / dx if dx > 1e-9 else np.inf, (xmin - x) / dx if dx < -1e-9 else np.inf,
                  (ymax - y) / dy if dy > 1e-9 else np.inf, (ymin - y) / dy if dy < -1e-9 else np.inf):
            best = min(best, t)
        for cx, cy, r in circles:
            ox, oy = x - cx, y - cy
            b = ox * dx + oy * dy
            c = ox * ox + oy * oy - r * r
            disc = b * b - c
            if disc >= 0:
                t = -b - math.sqrt(disc)
                if t > 0:
                    best = min(best, t)
        ranges[i] = best + RNG.normal(0, noise) if best <= max_range else np.inf
    return ranges


def background(pose=(0.0, 0.0, 0.0), params=None, circles=()):
    params = params or lidar.LidarParams()
    grid = lidar.BackgroundGrid(pose[:2], params)
    while not grid.ready:
        pts = points_odom(raycast(pose, circles), pose, params)[0]
        grid.add_reference(pts[np.all(np.isfinite(pts), axis=1)])
    return grid, params


def points_odom(ranges, pose, params):
    angles, r, valid, xy = lidar.scan_to_points(ranges, 0.0, INC, 0.12, 3.5, params)
    return lidar.to_frame(xy, *pose), angles, r, valid, xy


def detect(grid, params, pose, circles):
    pts, angles, r, valid, xy = points_odom(raycast(pose, circles), pose, params)
    fg = valid & grid.foreground(pts)
    balls, rejected = lidar.detect_balls(angles, r, xy, fg, INC, BALL_R, params)
    centres = [lidar.to_frame(b.center[None, :], *pose)[0] for b in balls]
    return balls, rejected, centres, fg, pts


class LidarTests(unittest.TestCase):
    def test_static_room_is_all_background(self):
        grid, params = background()
        _, _, _, fg, _ = detect(grid, params, (0, 0, 0), [])
        self.assertLessEqual(int(fg.sum()), 1)

    def test_detects_ball_and_centre(self):
        grid, params = background()
        for truth in ((1.2, 0.5), (0.6, -0.4), (-0.8, 1.0)):
            with self.subTest(truth=truth):
                balls, _, centres, _, _ = detect(grid, params, (0, 0, 0), [(truth[0], truth[1], BALL_R)])
                self.assertEqual(len(balls), 1)
                self.assertLess(np.hypot(*(centres[0] - truth)), 0.03)

    def test_far_ball_with_few_points(self):
        # A longer room so the ball can be 3 m out with open floor behind it.
        params = lidar.LidarParams(max_range=4.0)
        room = (-4.5, 2.0, -1.2, 1.8)
        grid = lidar.BackgroundGrid((0, 0), params)
        while not grid.ready:
            pts = points_odom(raycast((0, 0, 0), room=room, max_range=4.0), (0, 0, 0), params)[0]
            grid.add_reference(pts[np.all(np.isfinite(pts), axis=1)])
        truth = (-3.0, 0.2)
        pts, angles, r, valid, xy = points_odom(
            raycast((0, 0, 0), [(truth[0], truth[1], BALL_R)], room=room, max_range=4.0), (0, 0, 0), params)
        fg = valid & grid.foreground(pts)
        balls, _ = lidar.detect_balls(angles, r, xy, fg, INC, BALL_R, params)
        self.assertEqual(len(balls), 1)
        self.assertGreaterEqual(balls[0].n_points, 2)
        centre = lidar.to_frame(balls[0].center[None, :], 0, 0, 0)[0]
        self.assertLess(np.hypot(*(centre - truth)), 0.06)

    def test_ball_close_to_wall_is_separated(self):
        grid, params = background()
        truth = (1.75, -0.4)   # 0.14 m between the ball's surface and the x = 2.0 wall
        balls, _, centres, _, _ = detect(grid, params, (0, 0, 0), [(truth[0], truth[1], BALL_R)])
        self.assertEqual(len(balls), 1)
        self.assertLess(np.hypot(*(centres[0] - truth)), 0.04)

    def test_big_object_rejected(self):
        grid, params = background()
        balls, rejected, _, _, _ = detect(grid, params, (0, 0, 0), [(1.2, 0.0, 0.35)])
        self.assertEqual(len(balls), 0)
        self.assertTrue(any("wide" in r.reason or "deep" in r.reason for r in rejected))

    def test_ball_across_scan_start(self):
        grid, params = background()
        truth = (1.0, 0.0)     # bearing 0: the cluster wraps from beam 359 to beam 0
        balls, _, centres, _, _ = detect(grid, params, (0, 0, 0), [(truth[0], truth[1], BALL_R)])
        self.assertEqual(len(balls), 1)
        self.assertLess(np.hypot(*(centres[0] - truth)), 0.03)
        self.assertTrue(balls[0].beam_index < 5 or balls[0].beam_index > 355)

    def test_background_still_works_after_robot_moves(self):
        grid, params = background()
        pose = (0.3, 0.15, 0.4)            # robot dodged and turned
        truth = (1.0, 1.0)
        balls, _, centres, fg, _ = detect(grid, params, pose, [(truth[0], truth[1], BALL_R)])
        self.assertEqual(len(balls), 1)
        self.assertLess(np.hypot(*(centres[0] - truth)), 0.03)

    def test_parked_object_is_learned(self):
        params = lidar.LidarParams(learn_scans=5)
        grid, _ = background(params=params)
        parked = [(1.0, -0.5, BALL_R)]
        for _ in range(5):
            balls, _, _, fg, pts = detect(grid, params, (0, 0, 0), parked)
            grid.learn(pts[fg])
        self.assertEqual(len(balls), 1)              # still seen on the last scan before learning
        balls, _, _, fg, _ = detect(grid, params, (0, 0, 0), parked)
        self.assertEqual(len(balls), 0)              # now part of the background

    def test_moving_ball_is_not_learned(self):
        params = lidar.LidarParams(learn_scans=5)
        grid, _ = background(params=params)
        for k in range(10):
            balls, _, _, fg, pts = detect(grid, params, (0, 0, 0), [(1.5 - 0.15 * k, 0.6, BALL_R)])
            grid.learn(pts[fg])
            self.assertEqual(len(balls), 1)

    def test_params_from_dict_casts_types(self):
        p = lidar.LidarParams.from_dict({"min_points": 3.0, "max_gap": 1, "unknown": 5})
        self.assertIsInstance(p.min_points, int)
        self.assertIsInstance(p.max_gap, float)

    def test_dilate(self):
        m = np.zeros((5, 5), bool)
        m[2, 2] = True
        self.assertEqual(int(lidar._dilate(m, 1).sum()), 9)
        m[0, 0] = True
        self.assertEqual(int(lidar._dilate(m, 1).sum()), 9 + 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
