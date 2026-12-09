#!/usr/bin/env python3
"""Tests for evader.seeker (find the red ball and drive to it) in the simulator. No ROS.

Run:  python3 evader/test/test_seeker.py      (~15 s)
"""
import math
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from evader import seeker, sim  # noqa: E402

ROOM = (-2.0, 3.5, -2.0, 2.0)


def run(ball, room=ROOM, obstacles=(), duration=60.0, seed=1, use_scan=True, vel=None, params=None, start=(0, 0, 0),
        **camera_faults):
    sk = seeker.BallSeeker(params)
    s = sim.SeekerSim(sk, sim.SimConfig(seed=seed, room=room, obstacles=list(obstacles), camera_yaws=[0.0],
                                        lidar_ball=False), ball_xy=ball, use_scan=use_scan, start_pose=start,
                      **camera_faults)
    r = s.run(duration, ball_velocity_at=vel)
    r.beeps = s.beeps
    return r


class SeekerSimTests(unittest.TestCase):
    def assert_arrived(self, r):
        self.assertTrue(r.found, r.events[-10:])
        self.assertEqual(r.final_state, "ARRIVED", r.states)
        self.assertLess(r.final_distance, 0.45)            # stopped close ...
        self.assertGreater(r.min_ball_gap, 0.05)           # ... without touching the ball
        self.assertLess(abs(r.final_bearing), math.radians(12))   # facing it
        self.assertGreater(r.min_wall_gap, 0.0)            # never hit anything

    def test_ball_straight_ahead(self):
        r = run((2.0, 0.0))
        self.assert_arrived(r)
        self.assertLess(r.time_to_arrive, 20.0)

    def test_ball_behind_found_by_spinning(self):
        r = run((-1.5, 0.4))
        self.assert_arrived(r)
        self.assertNotIn("SEARCH_MOVE", r.states)

    def test_far_ball_found_by_wandering(self):
        r = run((5.6, 0.8), room=(-1.0, 7.0, -2.0, 2.0), duration=180.0)
        self.assert_arrived(r)
        self.assertIn("SEARCH_MOVE", r.states)

    def test_goes_around_a_box(self):
        r = run((2.5, 0.0), obstacles=[(1.2, 0.32, 0.25)])            # in the path, not hiding the ball
        self.assert_arrived(r)
        self.assertIn("DETOUR", r.states)

    def test_follows_a_ball_that_rolls_away(self):
        r = run((1.5, 0.0), room=(-2.0, 5.0, -2.0, 2.0), duration=50.0,
                vel=lambda t: (0.12, 0.0) if 20.0 < t < 30.0 else (0.0, 0.0))
        self.assert_arrived(r)
        self.assertGreaterEqual(r.states.count("ARRIVED"), 2)

    def test_works_without_lidar(self):
        self.assert_arrived(run((2.0, 0.5), use_scan=False))

    def test_stays_in_the_search_area(self):
        r = run((50.0, 50.0), room=(-6.0, 6.0, -6.0, 6.0), duration=120.0)   # no ball to find
        self.assertFalse(r.found)
        self.assertLess(r.max_from_start, seeker.SeekerParams().area_radius + 0.5)
        self.assertGreater(r.min_wall_gap, 0.0)


class RealRobotProblemsTests(unittest.TestCase):
    """What went wrong on the robot on 2026-12-09: it reached the ball, then drove away."""

    def assert_stays(self, r, max_distance=0.5):
        self.assertTrue(r.found, r.events[-12:])
        self.assertEqual(r.final_state, "ARRIVED", r.states)
        self.assertLess(r.final_distance, max_distance)
        self.assertGreater(r.min_ball_gap, 0.03)
        self.assertNotIn("DETOUR", r.states)          # never mistook the ball for an obstacle
        self.assertNotIn("LOST", r.states)

    def test_uncalibrated_camera_overestimates_distance(self):
        self.assert_stays(run((1.8, 0.2), duration=45.0, range_bias=1.3))

    def test_uncalibrated_camera_underestimates_distance(self):
        # camera-only: it stops where the camera thinks 0.38 m is (calibrate the camera to fix)
        self.assert_stays(run((1.8, 0.2), duration=45.0, range_bias=0.75), max_distance=0.56)

    def test_camera_cannot_see_the_ball_up_close(self):
        # loses it at 0.45 m: drives the last bit blind, can't confirm, backs up, sees it, ARRIVED
        r = run((1.8, 0.2), duration=45.0, camera_min_range=0.45)
        self.assert_stays(r, max_distance=0.7)
        self.assertIn("CHECK", r.states)

    def test_ball_too_low_for_the_lidar(self):
        self.assert_stays(run((1.8, 0.2), duration=45.0, camera_min_range=0.45, ball_in_scan=False),
                          max_distance=0.7)

    def test_bogus_far_detections_do_not_pull_it_away(self):
        self.assert_stays(run((1.8, 0.2), duration=45.0, false_far_rate=0.1))

    def test_all_problems_together_and_it_stays_for_a_while(self):
        r = run((1.8, 0.2), duration=70.0, range_bias=1.3, camera_min_range=0.45, false_far_rate=0.1,
                miss_rate=0.4)
        self.assert_stays(r, max_distance=0.7)
        self.assertLess(r.time_to_arrive, 30.0)        # then held its spot for 40+ s

    def test_announces_arrival_once(self):
        sk = seeker.BallSeeker()
        s = sim.SeekerSim(sk, sim.SimConfig(seed=3, room=ROOM, camera_yaws=[0.0], lidar_ball=False), ball_xy=(1.5, 0.0))
        arrivals = []
        orig = sk.step

        def spy(inp):
            out = orig(inp)
            if out.arrived:
                arrivals.append(out.events)
            return out
        sk.step = spy
        s.run(40.0)
        self.assertEqual(len(arrivals), 1)
        self.assertTrue(any("REACHED THE BALL" in e for e in arrivals[0]))


class CameraOnlyTests(unittest.TestCase):
    """2026-12-09, second run: it "reached the ball" at chair legs and boxes the LiDAR took for the
    ball, and drove into them. Now only the camera says where the ball is; the LiDAR is a bumper."""

    def test_obstacles_near_the_ball_are_not_taken_for_it_or_hit(self):
        for seed in range(3):
            r = run((1.8, 0.2), seed=seed, obstacles=[(1.25, 0.45, 0.06), (2.3, -0.05, 0.1), (0.9, -0.35, 0.08)],
                    miss_rate=0.3)
            self.assertEqual(r.final_state, "ARRIVED", r.states)
            self.assertLess(r.final_distance, 0.5)
            self.assertGreater(r.min_wall_gap, 0.0)

    def test_never_arrives_without_a_ball(self):
        obstacles = [(1.0, 0.3, 0.15), (-0.8, 0.9, 0.2), (0.4, -1.1, 0.1), (1.8, -0.6, 0.25)]
        r = run((50.0, 50.0), obstacles=obstacles, duration=90.0)
        self.assertFalse(r.found, r.events[-10:])
        self.assertEqual(r.beeps, 0)
        self.assertGreater(r.min_wall_gap, 0.0)

    def test_ball_picked_up_during_the_approach(self):
        r = run((2.0, 0.0), duration=30.0, ball_removed_at=5.0)
        self.assertNotIn("ARRIVED", r.states)
        self.assertEqual(r.beeps, 0)
        self.assertIn(r.final_state, ("SEARCH_SPIN", "SEARCH_MOVE"))

    def test_ball_picked_up_after_arriving(self):
        r = run((1.5, 0.0), duration=40.0, ball_removed_at=20.0, beep_stall=2.5)
        self.assertTrue(r.found)
        after = r.states[r.states.index("ARRIVED"):]
        self.assertIn("CHECK", after)
        self.assertEqual(after.count("ARRIVED"), 1)
        self.assertEqual(r.beeps, 1)                     # one beep, on the real arrival
        self.assertIn(r.final_state, ("SEARCH_SPIN", "SEARCH_MOVE"))

    def test_detector_missing_frames(self):
        for seed in range(3):
            r = run((1.8, -0.3), seed=seed, miss_rate=0.4)
            self.assertEqual(r.final_state, "ARRIVED", r.states)
            self.assertLess(r.final_distance, 0.5)

    def test_lidar_never_moves_the_ball(self):
        sk = seeker.BallSeeker()
        wall = np.array([[0.6, y] for y in np.linspace(-0.3, 0.3, 25)])     # something nearer, same direction
        for k in range(6):
            out = sk.step(seeker.SeekerInputs(now=0.05 * k, pose=(0, 0, 0), pose_time=0.05 * k,
                                              detections=[(1.5, 0.0)], scan_base=wall))
        self.assertAlmostEqual(out.ball_range, 1.5, delta=0.02)

    def test_bumper_stops_it_before_anything(self):
        sk = seeker.BallSeeker()
        wall = np.array([[0.25, y] for y in np.linspace(-0.3, 0.3, 25)])    # 14 cm gap, ball "far" behind it
        for k in range(6):
            out = sk.step(seeker.SeekerInputs(now=0.05 * k, pose=(0, 0, 0), pose_time=0.05 * k,
                                              detections=[(1.5, 0.0)], scan_base=wall))
        self.assertLessEqual(out.v, 0.03)
        self.assertNotEqual(out.state, "ARRIVED")


class BeepStallTests(unittest.TestCase):
    """2026-12-09 run: the arrival beep froze odometry ~2.5 s; the seeker reset, spun, and
    "arrived" again and again at stale spots (even with the ball behind it)."""

    def test_beep_stall_does_not_reset_or_repeat(self):
        r = run((1.8, 0.2), duration=60.0, beep_stall=2.5, range_bias=1.3, camera_min_range=0.45)
        self.assertEqual(r.final_state, "ARRIVED", r.states)
        self.assertNotIn("WAITING", r.states[1:])
        self.assertNotIn("SEARCH_SPIN", r.states[r.states.index("ARRIVED"):])
        self.assertEqual(r.beeps, 1)
        self.assertLess(r.final_distance, 0.7)

    def test_long_odometry_loss_does_reset(self):
        sk = seeker.BallSeeker()
        for k in range(4):
            sk.step(seeker.SeekerInputs(now=0.05 * k, pose=(0, 0, 0), pose_time=0.05 * k, detections=[(1.0, 0.0)]))
        out = sk.step(seeker.SeekerInputs(now=1.0, pose=(0, 0, 0), pose_time=0.2))
        self.assertEqual(out.state, "APPROACH")                       # short gap: hold
        self.assertEqual((out.v, out.w), (0.0, 0.0))
        out = sk.step(seeker.SeekerInputs(now=6.0, pose=(0, 0, 0), pose_time=0.2))
        self.assertEqual(out.state, "WAITING")                        # 5+ s: start over
        self.assertIsNone(sk.ball)


class SeekerUnitTests(unittest.TestCase):
    def step(self, sk, t, dets=(), pose=(0.0, 0.0, 0.0), enabled=True, pose_time=None):
        return sk.step(seeker.SeekerInputs(now=t, pose=pose, pose_time=t if pose_time is None else pose_time,
                                           detections=list(dets), enabled=enabled))

    def test_single_false_detections_are_ignored(self):
        sk = seeker.BallSeeker()
        rng = np.random.default_rng(0)
        for k in range(200):
            dets = [tuple(rng.uniform([0.5, -1.5], [3.0, 1.5]))] if k % 7 == 0 else []   # random specks
            out = self.step(sk, 0.05 * k, dets)
        self.assertEqual(out.state, "SEARCH_SPIN")

    def test_three_hits_confirm_the_ball(self):
        sk = seeker.BallSeeker()
        for k in range(4):
            out = self.step(sk, 0.05 * k, [(1.5, 0.2)])
        self.assertEqual(out.state, "APPROACH")
        self.assertAlmostEqual(out.ball_range, math.hypot(1.5, 0.2), delta=0.05)

    def test_paused_never_moves(self):
        sk = seeker.BallSeeker()
        for k in range(20):
            out = self.step(sk, 0.05 * k, [(1.5, 0.0)], enabled=False)
            self.assertEqual((out.v, out.w), (0.0, 0.0))

    def test_no_odometry_stops(self):
        sk = seeker.BallSeeker()
        out = sk.step(seeker.SeekerInputs(now=1.0))
        self.assertEqual(out.state, "WAITING")
        self.assertEqual((out.v, out.w), (0.0, 0.0))
        self.assertTrue(any("odometry" in e for e in out.events))

    def test_does_not_arrive_at_a_ball_beside_it(self):
        sk = seeker.BallSeeker()
        b = (0.33 * math.cos(math.radians(60)), 0.33 * math.sin(math.radians(60)))   # close, 60 deg left
        for k in range(6):
            out = self.step(sk, 0.05 * k, [b])
        self.assertNotEqual(out.state, "ARRIVED")
        self.assertGreater(out.w, 0.0)                                  # turning to face it first

    def test_lost_far_ball_turns_back_then_searches(self):
        sk = seeker.BallSeeker()
        for k in range(4):
            self.step(sk, 0.05 * k, [(2.0, 1.0)])                       # ball ahead-left, then gone
        out = self.step(sk, 1.5)
        self.assertEqual(out.state, "LOST")
        self.assertGreater(out.w, 0.0)                                  # turning left, toward it
        out = self.step(sk, 1.5 + sk.p.lost_turn_time + 0.1)
        self.assertEqual(out.state, "SEARCH_SPIN")
        self.assertIsNone(sk.ball)                                      # stale position forgotten


if __name__ == "__main__":
    unittest.main(verbosity=2)
