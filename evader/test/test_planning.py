#!/usr/bin/env python3
"""Unit tests for motion (controller + dynamics), threat, planner and icp. No ROS.

Run:  python3 evader/test/test_planning.py
"""
import math
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from evader import icp, motion, planner, threat  # noqa: E402

MODEL = motion.RobotModel()
GAINS = motion.ControllerGains()


def run_segments(segments, pose=(0.0, 0.0, 0.0), horizon=10.0):
    ex = motion.PlanExecutor(segments, MODEL, GAINS)
    return motion.simulate(ex, MODEL, pose, (0.0, 0.0), 0.0, horizon, 0.02)


def ball_track(pos, vel, sigma_p=0.03, sigma_v=0.05, tid=1):
    p = np.diag([sigma_p ** 2, sigma_p ** 2, sigma_v ** 2, sigma_v ** 2])
    return threat.TrackState(tid, np.array([*pos, *vel], float), p, 0.0, True, True)


class MotionTests(unittest.TestCase):
    def test_dynamics_respect_limits(self):
        sim = motion.RobotSim(MODEL, (0, 0, 0))
        sim.command(5.0, 0.0)                       # way over the limit
        speeds = []
        for _ in range(100):
            sim.step(0.02)
            speeds.append(sim.v)
        self.assertAlmostEqual(max(speeds), MODEL.v_max, places=6)
        self.assertEqual(speeds[int(MODEL.linear_delay / 0.02) - 2], 0.0)   # nothing happens during the delay
        # accelerates no faster than the limit
        self.assertLessEqual(max(np.diff(speeds)) / 0.02, MODEL.linear_accel + 1e-6)

    def test_drive_stops_on_target(self):
        for d in (0.25, -0.4):
            _, poses, done = run_segments([motion.Drive(d)])
            self.assertIsNotNone(done)
            self.assertAlmostEqual(poses[-1, 0], d, delta=0.02)
            self.assertAlmostEqual(poses[-1, 1], 0.0, delta=0.01)

    def test_turn_stops_on_target(self):
        for a in (math.pi / 2, -math.pi / 4):
            _, poses, done = run_segments([motion.Turn(a)])
            self.assertIsNotNone(done)
            self.assertAlmostEqual(poses[-1, 2], a, delta=math.radians(4))

    def test_goto_and_turn_to_home(self):
        _, poses, done = run_segments([motion.GoTo(-0.4, 0.05), motion.TurnTo(0.0)],
                                      pose=(0.0, 0.0, 0.0), horizon=15.0)
        self.assertIsNotNone(done)
        self.assertLess(math.hypot(poses[-1, 0] + 0.4, poses[-1, 1] - 0.05), 0.04)
        self.assertLess(abs(poses[-1, 2]), math.radians(4))

    def test_goto_reverses_instead_of_turning_around(self):
        _, poses, _ = run_segments([motion.GoTo(-0.5, 0.0)], horizon=8.0)
        self.assertLess(np.max(np.abs(poses[:, 2])), math.radians(10))   # never turned around


class ThreatTests(unittest.TestCase):
    tp = threat.ThreatParams()

    def test_ball_aimed_at_robot_is_a_threat(self):
        t = threat.assess(ball_track((0.0, 2.5), (0.0, -1.0)), (0.0, 0.0), self.tp)
        self.assertTrue(t.is_threat)
        expected = (2.5 - self.tp.danger_radius(0.0)) / 1.0
        self.assertAlmostEqual(t.time_to_impact, expected, delta=0.15)
        self.assertLess(t.miss_distance, 0.05)

    def test_ball_passing_wide_is_not(self):
        t = threat.assess(ball_track((0.8, 2.5), (0.0, -1.0)), (0.0, 0.0), self.tp)
        self.assertFalse(t.is_threat)
        self.assertAlmostEqual(t.miss_distance, 0.8, delta=0.02)

    def test_receding_and_static_balls_are_not(self):
        self.assertFalse(threat.assess(ball_track((0.0, 1.0), (0.0, 1.0)), (0, 0), self.tp).is_threat)
        static = ball_track((0.0, 0.5), (0.0, 0.0))
        static.moving = False
        self.assertFalse(threat.assess(static, (0, 0), self.tp).is_threat)

    def test_friction_stops_slow_ball_short(self):
        tp = threat.ThreatParams(friction_decel=0.3)
        # 0.5 m/s at 0.3 m/s^2 stops after ~0.42 m: never reaches a robot 2 m away
        self.assertFalse(threat.assess(ball_track((0.0, 2.0), (0.0, -0.5)), (0, 0), tp).is_threat)
        self.assertTrue(threat.assess(ball_track((0.0, 2.0), (0.0, -0.5)), (0, 0), self.tp).is_threat)

    def test_uncertainty_widens_the_corridor(self):
        near_miss = ball_track((0.40, 2.5), (0.0, -1.0), sigma_v=0.01)
        self.assertFalse(threat.assess(near_miss, (0, 0), self.tp).is_threat)
        unsure = ball_track((0.40, 2.5), (0.0, -1.0), sigma_v=0.15)
        self.assertTrue(threat.assess(unsure, (0, 0), self.tp).is_threat)

    def test_sideways_sigma_ignores_along_track_uncertainty(self):
        tr = ball_track((0.0, 2.0), (0.0, -1.0))
        tr.p[3, 3] = 0.5 ** 2                       # very unsure about speed (along track) only
        _, sigma = threat.predict_ball(tr, np.array([0.0, 2.0]))
        self.assertLess(sigma[-1], 0.15)


class PlannerTests(unittest.TestCase):
    def setUp(self):
        self.tp = threat.ThreatParams(robot_radius=MODEL.radius)
        self.planner = planner.EscapePlanner(MODEL, GAINS, self.tp)

    def plan(self, tracks, scan=None, pose=(0.0, 0.0, 0.0), home=(0.0, 0.0)):
        threats = [threat.assess(t, pose[:2], self.tp) for t in tracks]
        return self.planner.plan(pose, (0.0, 0.0), 0.0, tracks, threats, scan, np.array(home))

    def test_ball_from_the_side_dodges_straight_without_turning(self):
        best, _ = self.plan([ball_track((0.0, 2.8), (0.0, -0.8))])
        self.assertTrue(best.feasible)
        self.assertTrue(best.name.startswith(("forward", "back")), best.name)

    def test_wall_in_front_makes_it_back_up(self):
        wall = np.array([[0.30, y] for y in np.linspace(-1, 1, 41)])
        best, _ = self.plan([ball_track((0.0, 2.8), (0.0, -0.8))], scan=wall)
        self.assertTrue(best.feasible)
        self.assertLess(best.end_pose[0], -0.1, best.name)
        self.assertGreater(best.static_clearance, self.planner.params.obstacle_margin)

    def test_ball_from_the_front_needs_a_turn_or_arc(self):
        best, _ = self.plan([ball_track((3.0, 0.0), (-0.6, 0.0))])
        self.assertTrue(best.feasible)
        self.assertGreater(abs(best.end_pose[1]), 0.2, best.name)   # got off the x axis

    def test_too_fast_and_close_is_infeasible(self):
        best, _ = self.plan([ball_track((0.0, 0.8), (0.0, -2.5))])
        self.assertFalse(best.feasible)
        self.assertLess(best.contact_clearance, 0.05)

    def test_leash_keeps_robot_near_home(self):
        _, plans = self.plan([ball_track((0.0, 2.8), (0.0, -0.8))], home=(0.0, 0.0))
        for p in plans:
            if p.feasible:
                self.assertLessEqual(p.home_distance, self.planner.params.leash)

    def test_commitment_keeps_direction_unless_contact(self):
        # ball path passes slightly in front of the robot: going back is best on its own
        tracks = [ball_track((0.15, 2.8), (0.0, -0.8))]
        free, _ = self.plan(tracks)
        self.assertLess(free.end_pose[0], 0)
        # but if we are already committed to going forward and forward still avoids contact, keep going
        threats = [threat.assess(t, (0, 0), self.tp) for t in tracks]
        best, _ = self.planner.plan((0, 0, 0), (0, 0), 0.0, tracks, threats, None, np.zeros(2),
                                    prefer_vector=np.array([1.0, 0.0]), allow_reverse=False)
        self.assertGreater(best.end_pose[0], 0)

    def test_cached_and_direct_simulation_agree(self):
        segs = [motion.Turn(math.pi / 4), motion.Drive(0.3)]
        pose = (0.4, -0.2, 1.0)
        ex = motion.PlanExecutor(segs, MODEL, GAINS, "x")
        t1, p1, _ = self.planner.predict(ex, pose, (0.0, 0.0), 0.0, 4.0, segs, "x")
        t2, p2, _ = motion.simulate(ex, MODEL, pose, (0.0, 0.0), 0.0, 4.0, self.planner.params.dt)
        np.testing.assert_allclose(p1[:, :2], p2[:, :2], atol=1e-6)


def room_scan(pose, room=(-1.5, 2.0, -1.2, 1.8), noise=0.005, seed=0):
    """Points (robot frame) of a rectangular room seen from pose."""
    rng = np.random.default_rng(seed)
    x, y, yaw = pose
    pts = []
    for i in range(360):
        a = yaw + math.radians(i)
        dx, dy = math.cos(a), math.sin(a)
        ts = []
        if dx > 1e-9: ts.append((room[1] - x) / dx)
        if dx < -1e-9: ts.append((room[0] - x) / dx)
        if dy > 1e-9: ts.append((room[3] - y) / dy)
        if dy < -1e-9: ts.append((room[2] - y) / dy)
        r = min(ts) + rng.normal(0, noise)
        pts.append((r * math.cos(math.radians(i)), r * math.sin(math.radians(i))))
    # an extra box in the room breaks the symmetry of a plain rectangle
    return np.array(pts)


class IcpTests(unittest.TestCase):
    def test_recovers_small_offset(self):
        room = (-1.5, 2.0, -1.2, 1.8)
        ref = room_scan((0, 0, 0), room, seed=1)
        true = (0.06, -0.04, math.radians(4))
        cur = room_scan(true, room, seed=2)
        res = icp.align(cur, ref)
        self.assertAlmostEqual(res.dx, true[0], delta=0.01)
        self.assertAlmostEqual(res.dy, true[1], delta=0.01)
        self.assertAlmostEqual(res.dyaw, true[2], delta=math.radians(0.5))
        self.assertGreater(res.inliers, 0.9)

    def test_corrected_home(self):
        # robot believes it is at home (odom 0,0,0) but is really at true pose 'off' relative to home
        off = icp.IcpResult(0.05, 0.02, math.radians(3), 0.0, 1.0, 1)
        hx, hy, hyaw = icp.corrected_home((0.0, 0.0, 0.0), off)
        # driving from (0,0,0) to (hx,hy,hyaw) in odom must undo the offset: compose off with it -> identity
        c, s = math.cos(off.dyaw), math.sin(off.dyaw)
        self.assertAlmostEqual(off.dx + c * hx - s * hy, 0.0, places=9)
        self.assertAlmostEqual(off.dy + s * hx + c * hy, 0.0, places=9)
        self.assertAlmostEqual(off.dyaw + hyaw, 0.0, places=9)


if __name__ == "__main__":
    unittest.main(verbosity=2)
