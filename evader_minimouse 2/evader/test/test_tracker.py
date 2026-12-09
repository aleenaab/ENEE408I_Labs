#!/usr/bin/env python3
"""Unit tests for evader.tracking with simulated camera (30 Hz) + LiDAR (5 Hz) detections. No ROS.

Run:  python3 evader/test/test_tracker.py
"""
import math
import os
import random
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from evader import tracking  # noqa: E402
from evader.tracking import Measurement, MultiTracker, SOURCE_CAMERA, SOURCE_LIDAR  # noqa: E402

ROBOT = np.array([0.0, 0.0])


def camera_meas(t, p, rng, rel=0.05, tan=0.01):
    """Camera-like noise: ~5% along the line of sight, ~1 cm across it."""
    los = p - ROBOT
    d = np.linalg.norm(los)
    u = los / d
    n = np.array([-u[1], u[0]])
    r = (rel * d) ** 2 * np.outer(u, u) + tan ** 2 * np.outer(n, n)
    z = rng.multivariate_normal(p, r)
    return Measurement(t, z, r, SOURCE_CAMERA)


def lidar_meas(t, p, rng, sigma=0.03):
    r = sigma ** 2 * np.eye(2)
    return Measurement(t, rng.multivariate_normal(p, r), r, SOURCE_LIDAR)


def rolling_ball_events(start, vel, t_end, rng, cam_delay=0.04, lidar_delay=0.2, t0=0.0):
    """(arrival_time, measurement) for a ball rolling at constant velocity, in arrival order."""
    start, vel = np.asarray(start, float), np.asarray(vel, float)
    events = []
    for t in np.arange(t0, t_end, 1 / 30.0):
        events.append((t + cam_delay, camera_meas(t, start + vel * (t - t0), rng)))
    for t in np.arange(t0 + 0.013, t_end, 0.2):
        events.append((t + lidar_delay, lidar_meas(t, start + vel * (t - t0), rng)))
    events.sort(key=lambda e: e[0])
    return events


def run(events, tracker=None, until=None):
    tracker = tracker or MultiTracker()
    for arrival, meas in events:
        if until is not None and arrival > until:
            break
        tracker.add_measurement(meas)
        tracker.prune(arrival)
    return tracker


class KalmanTests(unittest.TestCase):
    def test_constant_velocity_prediction(self):
        kf = tracking.KalmanCV([0, 0, 1.0, -0.5], np.eye(4) * 1e-6, 0.0, q=0.0)
        x, _ = kf.predicted(2.0)
        np.testing.assert_allclose(x, [2.0, -1.0, 1.0, -0.5], atol=1e-12)

    def test_update_pulls_towards_measurement(self):
        kf = tracking.KalmanCV([0, 0, 0, 0], np.diag([1, 1, 1, 1.0]), 0.0, q=1.0)
        kf.update(np.array([1.0, 0.0]), np.eye(2) * 1.0)
        self.assertAlmostEqual(kf.x[0], 0.5, places=6)
        self.assertLess(kf.p[0, 0], 1.0)


class TrackerTests(unittest.TestCase):
    def test_rolling_ball_velocity_and_position(self):
        rng = np.random.default_rng(1)
        truth_v = np.array([-1.0, 0.1])
        start = np.array([3.0, 0.2])
        events = rolling_ball_events(start, truth_v, 2.0, rng)
        tracker = MultiTracker()
        vel_errors, pos_errors = [], []
        for arrival, meas in events:
            tracker.add_measurement(meas)
            tracker.prune(arrival)
            if arrival > 1.0 and tracker.confirmed():
                x, _ = tracker.confirmed()[0].state(arrival)
                vel_errors.append(np.linalg.norm(x[2:] - truth_v))
                pos_errors.append(np.linalg.norm(x[:2] - (start + truth_v * arrival)))
        tracks = tracker.confirmed()
        self.assertEqual(len(tracks), 1)
        track = tracks[0]
        now = events[-1][0]
        # Camera noise here is a pessimistic 5% of range per frame.
        self.assertLess(np.sqrt(np.mean(np.square(vel_errors))), 0.15)
        self.assertLess(np.sqrt(np.mean(np.square(pos_errors))), 0.06)
        self.assertEqual(track.sources, SOURCE_CAMERA | SOURCE_LIDAR)
        self.assertGreater(track.replays, 0)          # late LiDAR data was re-ordered
        self.assertTrue(track.is_moving(now))

    def test_confirms_quickly(self):
        rng = np.random.default_rng(2)
        events = rolling_ball_events([2.5, 0.0], [-1.2, 0.0], 1.0, rng)
        first = events[0][0]
        tracker = MultiTracker()
        confirmed_at = None
        for arrival, meas in events:
            tracker.add_measurement(meas)
            if confirmed_at is None and tracker.confirmed():
                confirmed_at = arrival
        self.assertIsNotNone(confirmed_at)
        self.assertLess(confirmed_at - first, 0.15)    # 3 camera frames

    def test_velocity_converges_within_half_a_second(self):
        rng = np.random.default_rng(3)
        truth_v = np.array([-0.8, 0.3])
        events = rolling_ball_events([2.5, -0.5], truth_v, 0.6, rng)
        tracker = run(events)
        x, _ = tracker.confirmed()[0].state(0.6)
        self.assertLess(np.linalg.norm(x[2:] - truth_v), 0.15)

    def test_lidar_only_ball_is_confirmed(self):
        # Ball approaching from behind the camera: only the 360 deg LiDAR sees it.
        rng = np.random.default_rng(4)
        tracker = MultiTracker()
        for k in range(6):
            t = 0.2 * k
            tracker.add_measurement(lidar_meas(t, np.array([-2.5 + 0.9 * t, 0.1]), rng))
            tracker.prune(t + 0.2)
        tracks = tracker.confirmed()
        self.assertEqual(len(tracks), 1)
        x, _ = tracks[0].state(1.0)
        self.assertAlmostEqual(x[2], 0.9, delta=0.3)   # 6 LiDAR scans only

    def test_out_of_order_equals_in_order(self):
        rng = np.random.default_rng(5)
        events = rolling_ball_events([2.0, 0.3], [-0.7, 0.0], 1.5, rng)
        by_arrival = run(events).confirmed()[0]
        in_order = run(sorted(events, key=lambda e: e[1].t)).confirmed()[0]
        x1, p1 = by_arrival.state(1.6)
        x2, p2 = in_order.state(1.6)
        np.testing.assert_allclose(x1, x2, atol=1e-9)
        np.testing.assert_allclose(p1, p2, atol=1e-9)

    def test_static_object_not_moving(self):
        rng = np.random.default_rng(6)
        tracker = MultiTracker()
        for t in np.arange(0, 2.0, 1 / 30.0):
            tracker.add_measurement(camera_meas(t, np.array([1.5, 0.8]), rng))
        track = tracker.confirmed()[0]
        speed, sigma = track.speed_stats(2.0)
        self.assertLess(speed, 0.25)                  # noise alone gives a small apparent speed ...
        self.assertFalse(track.is_moving(2.0))        # ... which is not significant

    def test_sparse_clutter_never_confirms(self):
        random.seed(7)
        rng = np.random.default_rng(7)
        tracker = MultiTracker()
        confirmed_ever = 0
        t = 0.0
        while t < 20.0:
            t += random.expovariate(3.0)                # ~3 false detections per second
            p = rng.uniform([-3, -3], [3, 3])
            tracker.add_measurement(camera_meas(t, p, rng))
            tracker.prune(t)
            confirmed_ever += len(tracker.confirmed())
        self.assertEqual(confirmed_ever, 0)

    def test_track_dropped_after_timeout(self):
        rng = np.random.default_rng(8)
        tracker = run(rolling_ball_events([2.0, 0.0], [-1.0, 0.0], 1.0, rng))
        self.assertEqual(len(tracker.confirmed()), 1)
        tracker.prune(1.0 + tracker.params.confirmed_timeout + 0.3)
        self.assertEqual(len(tracker.tracks), 0)

    def test_two_balls_two_tracks(self):
        rng = np.random.default_rng(9)
        events = rolling_ball_events([2.5, 1.0], [-1.0, 0.0], 1.5, rng) + \
            rolling_ball_events([2.5, -1.0], [-0.6, 0.2], 1.5, rng)
        events.sort(key=lambda e: e[0])
        tracker = run(events)
        tracks = tracker.confirmed()
        self.assertEqual(len(tracks), 2)
        speeds = sorted(t.speed_stats(1.5)[0] for t in tracks)
        self.assertAlmostEqual(speeds[0], math.hypot(0.6, 0.2), delta=0.12)
        self.assertAlmostEqual(speeds[1], 1.0, delta=0.12)

    def test_duplicate_tracks_merge(self):
        params = tracking.TrackerParams(gate=0.5)       # tiny gate forces a second track to start
        tracker = MultiTracker(params)
        rng = np.random.default_rng(10)
        for t in np.arange(0, 0.5, 1 / 30.0):
            tracker.add_measurement(camera_meas(t, np.array([1.0, 0.5]), rng, rel=0.01))
        tracker.prune(0.5)
        self.assertLessEqual(len(tracker.confirmed()), 1)

    def test_params_from_dict(self):
        p = tracking.TrackerParams.from_dict({"confirm_hits": 4.0, "gate": 9, "publish_rate": 30})
        self.assertIsInstance(p.confirm_hits, int)
        self.assertIsInstance(p.gate, float)


if __name__ == "__main__":
    unittest.main(verbosity=2)
