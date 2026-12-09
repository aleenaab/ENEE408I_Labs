#!/usr/bin/env python3
"""Unit tests for evader.geometry and evader.vision. No ROS needed.

Run from anywhere:   python3 evader/test/test_vision.py
(or `python3 -m pytest evader/test` if pytest is installed)

The tests render a synthetic red ball where we know the true position, run the
real detector on it, and check the recovered 3D position.
"""
import math
import os
import sys
import unittest

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from evader import geometry, vision  # noqa: E402

W, H = 320, 240
BALL_D = 0.22
CAM = vision.PinholeCamera.from_fov(W, H, 60.0)
# Sideways stance: camera 0.20 m up, looking left, tilted 0.10 rad down.
MOUNT = geometry.camera_mount_transform(0.0, 0.05, 0.20, math.pi / 2, 0.10)


def render_ball(ball_base, bgr=(0, 0, 200), background=(110, 120, 115), camera=CAM, mount=MOUNT,
                diameter=BALL_D):
    """Draw the ball as the camera would see it. Returns (image, true centre pixel, radius px)."""
    t_optical_base = np.linalg.inv(mount)
    p = geometry.apply(t_optical_base, ball_base)
    u, v = camera.project(p)
    dist = float(np.linalg.norm(p))
    r_px = camera.f * math.tan(math.asin((diameter / 2) / dist))
    img = np.full((camera.height, camera.width, 3), background, np.uint8)
    cv2.circle(img, (int(round(u)), int(round(v))), int(round(r_px)), bgr, -1, lineType=cv2.LINE_AA)
    return img, (u, v), r_px


class GeometryTests(unittest.TestCase):
    def test_optical_axes(self):
        # Optical z must be the camera body's forward (x) axis, optical x its right (-y), optical y down (-z).
        r = geometry.R_LINK_OPTICAL
        np.testing.assert_allclose(r @ [0, 0, 1], [1, 0, 0], atol=1e-9)
        np.testing.assert_allclose(r @ [1, 0, 0], [0, -1, 0], atol=1e-9)
        np.testing.assert_allclose(r @ [0, 1, 0], [0, 0, -1], atol=1e-9)

    def test_mount_looks_left_and_down(self):
        look = MOUNT[:3, :3] @ [0, 0, 1]
        self.assertAlmostEqual(math.atan2(look[1], look[0]), math.pi / 2, places=6)
        self.assertAlmostEqual(math.asin(-look[2]), 0.10, places=6)

    def test_quaternion_matches_euler(self):
        yaw = 0.7
        q = (0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2))
        np.testing.assert_allclose(geometry.quat_to_matrix(*q), geometry.euler_to_matrix(yaw, 0, 0),
                                   atol=1e-12)

    def test_wrap(self):
        self.assertAlmostEqual(geometry.wrap_angle(3 * math.pi / 2), -math.pi / 2)


class DetectionTests(unittest.TestCase):
    params = vision.DetectorParams()

    def test_finds_ball_centre_and_radius(self):
        img, (u, v), r = render_ball([0.2, 1.5, 0.11])
        cand, _, _ = vision.detect_ball(img, self.params)
        self.assertIsNotNone(cand)
        self.assertLess(math.hypot(cand.u - u, cand.v - v), 1.5)
        # The raw blob is ~1-1.5 px wider than the true silhouette (mask-edge bias,
        # removed later by NoiseParams.radius_bias_px).
        self.assertLess(abs(cand.radius - r), 2.0)
        self.assertFalse(cand.touches_edge)

    def test_red_hue_wraparound_band(self):
        img, _, _ = render_ball([0.0, 1.5, 0.11], bgr=(60, 0, 200))   # hue ~170, the upper red band
        cand, _, _ = vision.detect_ball(img, self.params)
        self.assertIsNotNone(cand)

    def test_rejects_non_red_and_non_round(self):
        img = np.full((H, W, 3), (110, 120, 115), np.uint8)
        cv2.circle(img, (160, 120), 20, (200, 0, 0), -1)            # blue ball
        cv2.rectangle(img, (20, 200), (300, 210), (0, 0, 200), -1)   # long red stick
        cand, _, _ = vision.detect_ball(img, self.params)
        self.assertIsNone(cand)

    def test_picks_ball_over_small_red_clutter(self):
        img, (u, v), _ = render_ball([0.0, 1.2, 0.11])
        cv2.circle(img, (20, 20), 4, (0, 0, 200), -1)
        cand, _, cands = vision.detect_ball(img, self.params)
        self.assertLess(math.hypot(cand.u - u, cand.v - v), 1.5)

    def test_huge_close_ball_is_not_reported_as_a_far_fragment(self):
        # A ball right in front of the lens: cut off by the frame, split by dark grooves,
        # with one small round piece. That piece must not be reported as a tiny far ball.
        img = np.full((H, W, 3), (40, 45, 50), np.uint8)
        cv2.circle(img, (110, 40), 170, (60, 60, 230), -1)          # pink-red ball, mostly off-frame
        cv2.line(img, (0, 150), (320, 60), (40, 40, 60), 8)          # groove
        cv2.line(img, (200, 0), (260, 240), (40, 40, 60), 8)         # groove
        cand, _, cands = vision.detect_ball(img, vision.DetectorParams())
        small = [c for c in cands if c.radius < 20]
        self.assertEqual(small, [])
        if cand is not None:
            self.assertGreater(cand.radius, 40)

    def test_small_far_ball_next_to_big_red_object_still_found(self):
        img = np.full((H, W, 3), (40, 45, 50), np.uint8)
        cv2.rectangle(img, (0, 0), (120, 240), (60, 60, 230), -1)    # big red wall-sized object, left
        cv2.circle(img, (250, 160), 12, (0, 0, 210), -1)             # real ball far from it
        cand, _, _ = vision.detect_ball(img, vision.DetectorParams())
        self.assertIsNotNone(cand)
        self.assertAlmostEqual(cand.u, 250, delta=2)

    def test_edge_ball_flagged(self):
        img = np.full((H, W, 3), (110, 120, 115), np.uint8)
        cv2.circle(img, (5, 120), 25, (0, 0, 200), -1)
        cand, _, _ = vision.detect_ball(img, vision.DetectorParams(min_fill_ratio=0.2))
        self.assertIsNotNone(cand)
        self.assertTrue(cand.touches_edge)


class EstimationTests(unittest.TestCase):
    # Bias measured for this synthetic renderer + default blur (see test_fit_radius_model);
    # on the robot it comes from tools/range_check.py.
    noise = vision.NoiseParams(radius_bias_px=1.3)

    def check_position(self, truth, tol_frac):
        img, _, _ = render_ball(truth)
        cand, _, _ = vision.detect_ball(img, vision.DetectorParams())
        est = vision.estimate_position(cand, CAM, MOUNT, BALL_D, self.noise)
        self.assertIsNotNone(est)
        true_range = math.hypot(truth[0] - MOUNT[0, 3], truth[1] - MOUNT[1, 3])
        err = math.hypot(est.position[0] - truth[0], est.position[1] - truth[1])
        self.assertLess(err, tol_frac * true_range,
                        "truth %s est %s (size %.3f ground %.3f)" % (truth, est.position, est.range_size,
                                                                       est.range_ground))
        # Reported 1-sigma range uncertainty should be honest: error within ~3 sigma.
        self.assertLess(abs(est.range - true_range), 3.0 * est.range_sigma + 0.01)
        return est

    def test_positions_across_the_view(self):
        for truth in ([0.0, 0.6, 0.11], [0.3, 1.0, 0.11], [-0.5, 2.0, 0.11], [0.4, 3.0, 0.11]):
            with self.subTest(truth=truth):
                est = self.check_position(truth, 0.06)
                self.assertFalse(est.cues_disagree)

    def test_camera_mounted_on_its_side(self):
        # Front camera rolled 90 deg (picture sideways), as on our robot: both cues must still agree.
        mount = geometry.camera_mount_transform(0.06, 0.0, 0.20, math.radians(8), math.radians(8), math.pi / 2)
        for truth in ([1.0, 0.0, 0.11], [2.0, 0.3, 0.11]):
            with self.subTest(truth=truth):
                img, _, _ = render_ball(truth, mount=mount)
                cand, _, _ = vision.detect_ball(img, vision.DetectorParams())
                est = vision.estimate_position(cand, CAM, mount, BALL_D, self.noise)
                self.assertIsNotNone(est)
                self.assertTrue(math.isfinite(est.range_ground))
                self.assertFalse(est.cues_disagree)
                self.assertLess(math.hypot(est.position[0] - truth[0], est.position[1] - truth[1]), 0.08)

    def test_both_cues_used_and_agree(self):
        est = self.check_position([0.0, 1.5, 0.11], 0.05)
        self.assertTrue(math.isfinite(est.range_size))
        self.assertTrue(math.isfinite(est.range_ground))
        self.assertLess(abs(est.range_size - est.range_ground), 0.1)

    def test_covariance_is_long_along_line_of_sight(self):
        est = self.check_position([0.0, 2.5, 0.11], 0.06)
        eigvals, eigvecs = np.linalg.eigh(est.covariance[:2, :2])
        major = eigvecs[:, np.argmax(eigvals)]
        los = np.array([est.position[0] - MOUNT[0, 3], est.position[1] - MOUNT[1, 3]])
        los /= np.linalg.norm(los)
        self.assertGreater(abs(float(major @ los)), 0.99)

    def test_wrong_diameter_triggers_disagreement(self):
        img, _, _ = render_ball([0.0, 1.0, 0.11])
        cand, _, _ = vision.detect_ball(img, vision.DetectorParams())
        est = vision.estimate_position(cand, CAM, MOUNT, 0.40, self.noise)   # we "think" it's 0.40 m
        self.assertTrue(est.cues_disagree)

    def test_size_only_when_not_on_floor(self):
        img, _, _ = render_ball([0.0, 1.5, 0.11])
        cand, _, _ = vision.detect_ball(img, vision.DetectorParams())
        est = vision.estimate_position(cand, CAM, MOUNT, BALL_D, self.noise, on_floor=False)
        self.assertTrue(math.isnan(est.range_ground))
        self.assertLess(abs(est.position[1] - 1.5), 0.1)

    def test_fit_radius_model_recovers_bias(self):
        dists, radii = [], []
        for y in (0.8, 1.5, 2.5, 3.5):
            truth = [0.0, y, 0.11]
            img, _, _ = render_ball(truth)
            cand, _, _ = vision.detect_ball(img, vision.DetectorParams())
            p = geometry.apply(np.linalg.inv(MOUNT), truth)
            dists.append(float(np.linalg.norm(p)))
            radii.append(cand.radius)
        k, bias = vision.fit_radius_model(dists, radii, BALL_D / 2, CAM.f)
        self.assertAlmostEqual(k, 1.0, delta=0.05)
        self.assertGreater(bias, 0.8)
        self.assertLess(bias, 1.8)
        k1, b1 = vision.fit_radius_model(dists[:1], radii[:1], BALL_D / 2, CAM.f)
        self.assertEqual(k1, 1.0)

    def test_scaled_intrinsics(self):
        cam_big = vision.PinholeCamera.from_fov(640, 480, 60.0)
        cam = cam_big.scaled_to(320, 240)
        self.assertAlmostEqual(cam.fx, CAM.fx, places=6)
        self.assertAlmostEqual(cam.cx, CAM.cx, places=6)

    def test_distortion_path_matches_plain_path_when_zero(self):
        cam = vision.PinholeCamera(CAM.fx, CAM.fy, CAM.cx, CAM.cy, W, H, dist=[1e-6, 0, 0, 0, 0])
        np.testing.assert_allclose(cam.pixel_to_ray(250, 60), CAM.pixel_to_ray(250, 60), atol=1e-4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
