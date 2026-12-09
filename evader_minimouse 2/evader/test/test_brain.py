#!/usr/bin/env python3
"""Closed-loop tests of the brain (state machine + planner + controller + ICP) in the simulator. No ROS.

Run:  python3 evader/test/test_brain.py      (~20 s)
"""
import math
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from evader import brain, sim, threat  # noqa: E402


def world(seed=0, **cfg):
    return sim.SimWorld(sim.SimConfig(seed=seed, **cfg))


class ClosedLoopTests(unittest.TestCase):
    def test_slow_ball_dodged_and_robot_returns_home(self):
        w = world(1)
        r = w.run([sim.aimed_ball((0, 0), 2.8, 90, 0.6)], 30.0)
        self.assertFalse(r.hit, r.events)
        self.assertGreater(r.min_gap, 0.1)
        for state in ("DODGING", "HOLDING", "RETURNING", "IDLE"):
            self.assertIn(state, r.states)
        self.assertEqual(r.final_state, "IDLE")
        self.assertLess(r.home_error, 0.04)
        self.assertLess(r.home_yaw_error, math.radians(5))
        self.assertFalse(r.shield_used)

    def test_repeats_cycle_after_cycle(self):
        w = world(2)
        rng = np.random.default_rng(3)
        for cycle in range(3):
            r = w.run([sim.aimed_ball(w.home_true[:2], 2.8, 90 + rng.uniform(-20, 20), 0.8, launch_time=1.5)], 30.0)
            self.assertFalse(r.hit, "cycle %d: %s" % (cycle, r.events))
            self.assertEqual(r.final_state, "IDLE")
            self.assertLess(r.home_error, 0.04)

    def test_too_fast_ball_deploys_shield(self):
        w = world(3)
        r = w.run([sim.aimed_ball((0, 0), 1.8, 90, 2.0)], 20.0)
        self.assertTrue(r.shield_used)
        self.assertIn("DEFENDING", r.states)
        self.assertEqual(r.final_state, "IDLE")         # still recovers and goes home

    def test_obstacle_in_front_makes_it_dodge_backwards(self):
        box = (0.42, 0.0, 0.12)                          # something 0.2 m in front of the robot's nose
        w = world(4, obstacles=[box])
        traj = []
        orig = w.robot.step

        def step(dt):
            orig(dt)
            traj.append((w.robot.x, w.robot.y))
        w.robot.step = step
        r = w.run([sim.aimed_ball((0, 0), 2.8, 90, 0.6)], 30.0)
        self.assertFalse(r.hit)
        traj = np.array(traj)
        self.assertLess(traj[:, 0].min(), -0.15)        # went backwards
        closest = np.min(np.hypot(traj[:, 0] - box[0], traj[:, 1] - box[1])) - box[2]
        self.assertGreater(closest, w.brain.model.radius)   # never touched the box

    def test_static_ball_never_triggers(self):
        w = world(5)
        ball = sim.SimBall((0.1, 0.9), (0.0, 0.0), 0.0)
        r = w.run([ball], 15.0, until_home=False)
        self.assertLess(r.max_excursion, 0.02)
        self.assertNotIn("DODGING", r.states)

    def test_ball_passing_wide_is_ignored(self):
        w = world(6)
        r = w.run([sim.aimed_ball((0, 0), 2.8, 90, 0.8, miss=0.9)], 15.0, until_home=False)
        self.assertLess(r.max_excursion, 0.02, r.events)

    def test_disabled_is_a_dry_run(self):
        w = world(7)
        r = w.run([sim.aimed_ball((0, 0), 2.8, 90, 0.6)], 12.0, enabled=False, until_home=False)
        self.assertLess(r.max_excursion, 0.005)
        self.assertIn("DISABLED", r.states)
        self.assertTrue(any("[dry run] would" in e for e in r.events))


    def test_front_and_back_cameras_without_lidar(self):
        for bearing in (0.0, 180.0, 10.0, 170.0):            # from in front of / behind the robot
            with self.subTest(bearing=bearing):
                w = world(8, camera_yaws=[0.0, math.pi], lidar_ball=False, room=(-4, 4, -4, 4))
                r = w.run([sim.aimed_ball((0, 0), 2.8, bearing, 0.6)], 30.0)
                self.assertFalse(r.hit, r.events)
                self.assertEqual(r.final_state, "IDLE")
                self.assertLess(r.home_error, 0.05)

    def test_runs_without_any_lidar_scan(self):
        b = brain.EvaderBrain(brain.BrainParams(use_scan=False))
        w = sim.SimWorld(sim.SimConfig(seed=9, camera_yaws=[0.0, math.pi], lidar_ball=False,
                                       room=(-4, 4, -4, 4)), b)
        r = w.run([sim.aimed_ball((0, 0), 2.8, 0.0, 0.6)], 30.0)
        self.assertFalse(r.hit, r.events)
        self.assertNotIn("FAULT", r.states)
        self.assertTrue(any("no LiDAR scan" in e for e in r.events))   # skipped re-alignment
        self.assertEqual(r.final_state, "IDLE")

    def test_ball_that_leaves_view_is_remembered(self):
        b = brain.EvaderBrain()
        b.threat_ids.add(7)
        t = threat.TrackState(7, np.array([0.0, 1.0, 0.0, -0.8]), np.eye(4) * 1e-3, 10.0)
        seen = b._with_ghosts([t], 10.0)
        self.assertEqual(len(seen), 1)
        later = b._with_ghosts([], 11.0)                 # out of view: still predicted
        self.assertEqual(len(later), 1)
        self.assertAlmostEqual(later[0].x[1], 0.2, places=6)
        self.assertEqual(b._with_ghosts([], 13.5), [])   # forgotten after ghost_duration


class FaultTests(unittest.TestCase):
    def inputs(self, now, odom_age=0.0, scan_age=0.0, tracks_age=0.0, enabled=True):
        scan = np.array([[math.cos(a) * 1.5, math.sin(a) * 1.5] for a in np.linspace(0, 2 * math.pi, 90)])
        return brain.BrainInputs(now=now, pose=(0.0, 0.0, 0.0), pose_time=now - odom_age, scan_base=scan,
                                 scan_time=now - scan_age, tracks=[], tracks_time=now - tracks_age,
                                 enabled=enabled)

    def test_waits_for_sensors_then_captures_home(self):
        b = brain.EvaderBrain()
        out = b.step(self.inputs(0.0, odom_age=5.0))
        self.assertEqual(out.state, "INIT")
        for k in range(30):
            out = b.step(self.inputs(1.0 + 0.05 * k))
        self.assertEqual(out.state, "IDLE")
        self.assertEqual(out.home, (0.0, 0.0, 0.0))

    def test_stale_odom_stops_and_recovers(self):
        b = brain.EvaderBrain()
        for k in range(30):
            b.step(self.inputs(0.05 * k))
        out = b.step(self.inputs(2.0, odom_age=1.0))
        self.assertEqual(out.state, "FAULT")
        self.assertEqual((out.v, out.w), (0.0, 0.0))
        for k in range(30):
            out = b.step(self.inputs(2.1 + 0.05 * k))
        self.assertEqual(out.state, "IDLE")

    def test_young_lidar_only_track_does_not_trigger(self):
        b = brain.EvaderBrain()
        for k in range(30):
            b.step(self.inputs(0.05 * k))
        p = np.diag([0.02 ** 2, 0.02 ** 2, 0.05 ** 2, 0.05 ** 2])
        t0 = 1.5

        def ball(now, age, sources):
            x = np.array([0.0, 1.2 - 1.0 * (now - t0), 0.0, -1.0])
            return threat.TrackState(1, x, p, now, True, True, age, sources)
        for k in range(4):                               # 0.2 s of a brand-new LiDAR-only track
            now = t0 + 0.05 * k
            inp = self.inputs(now)
            inp.tracks = [ball(now, 0.05 * k, 2)]
            out = b.step(inp)
        self.assertNotIn(out.state, ("DODGING", "DEFENDING"))
        for k in range(4):                               # the same track seen by the camera too
            now = t0 + 0.2 + 0.05 * k
            inp = self.inputs(now)
            inp.tracks = [ball(now, 0.2 + 0.05 * k, 3)]
            out = b.step(inp)
        self.assertIn(out.state, ("DODGING", "DEFENDING", "HOLDING"))

    def test_safety_stop_blocks_driving_into_a_wall(self):
        b = brain.EvaderBrain()
        wall = np.array([[0.14, y] for y in np.linspace(-0.3, 0.3, 13)])
        inp = brain.BrainInputs(now=0.0, pose=(0, 0, 0), scan_base=wall)
        b.out = brain.BrainOutput()
        v, w = b._safety(0.19, 0.0, inp)
        self.assertEqual(v, 0.0)
        v, w = b._safety(-0.19, 0.0, inp)                # backing away is fine
        self.assertEqual(v, -0.19)


if __name__ == "__main__":
    unittest.main(verbosity=2)
