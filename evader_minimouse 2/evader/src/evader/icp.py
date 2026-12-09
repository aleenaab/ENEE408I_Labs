"""2D ICP: where is the robot relative to home, according to the LiDAR?

Odometry drifts a little on every dodge, and over dozens of cycles "home" in odom would
wander away from the real home spot. At startup we store the LiDAR scan taken at home
(in the robot frame). After each return we align the current scan to it; the result is the
robot's true pose relative to home, which we use to correct the home goal.

Point-to-point ICP with a shrinking outlier threshold, brute-force nearest neighbours
(360 x 360 points is fine in numpy).
"""
import math
from dataclasses import dataclass

import numpy as np


@dataclass
class IcpResult:
    dx: float          # pose of the current robot frame expressed in the reference (home) frame
    dy: float
    dyaw: float
    rms: float         # m, residual of inlier pairs
    inliers: float     # fraction of current points with a match within min_dist
    iterations: int

    @property
    def offset(self):
        return math.hypot(self.dx, self.dy)


def _downsample(points, max_points):
    points = points[np.all(np.isfinite(points), axis=1)]
    if len(points) > max_points:
        points = points[np.linspace(0, len(points) - 1, max_points).astype(int)]
    return points


def align(current, reference, iterations=30, max_dist=0.30, min_dist=0.05, max_points=400):
    """Rigid transform that maps `current` points onto `reference` points (both robot-frame 2D)."""
    src = _downsample(np.asarray(current, float), max_points)
    dst = _downsample(np.asarray(reference, float), max_points)
    if len(src) < 10 or len(dst) < 10:
        return None
    rot = np.eye(2)
    trans = np.zeros(2)
    moved = src.copy()
    it = 0
    for it in range(1, iterations + 1):
        d2 = ((moved[:, None, :] - dst[None, :, :]) ** 2).sum(-1)
        nn = np.argmin(d2, axis=1)
        dist = np.sqrt(d2[np.arange(len(moved)), nn])
        thresh = max(min_dist, max_dist * (1.0 - (it - 1) / iterations))
        mask = dist < thresh
        if mask.sum() < 10:
            break
        a, b = moved[mask], dst[nn[mask]]
        mu_a, mu_b = a.mean(0), b.mean(0)
        h = (a - mu_a).T @ (b - mu_b)
        u, _, vt = np.linalg.svd(h)
        r_i = vt.T @ u.T
        if np.linalg.det(r_i) < 0:
            vt[1, :] *= -1
            r_i = vt.T @ u.T
        t_i = mu_b - r_i @ mu_a
        moved = moved @ r_i.T + t_i
        rot = r_i @ rot
        trans = r_i @ trans + t_i
        if np.hypot(*t_i) < 1e-4 and abs(math.atan2(r_i[1, 0], r_i[0, 0])) < 1e-4:
            break
    d2 = ((moved[:, None, :] - dst[None, :, :]) ** 2).sum(-1)
    dist = np.sqrt(d2.min(axis=1))
    inl = dist < min_dist
    rms = float(np.sqrt(np.mean(dist[inl] ** 2))) if inl.any() else math.inf
    return IcpResult(float(trans[0]), float(trans[1]), math.atan2(rot[1, 0], rot[0, 0]), rms,
                     float(inl.mean()), it)


def corrected_home(odom_pose, result):
    """Where true home is in odom, given the robot's odom pose and its ICP pose relative to home.

    result says: robot = home (+) (dx, dy, dyaw). So home = robot (+) inverse(dx, dy, dyaw).
    """
    x, y, yaw = odom_pose
    c, s = math.cos(result.dyaw), math.sin(result.dyaw)
    # inverse of (dx, dy, dyaw)
    ix = -(c * result.dx + s * result.dy)
    iy = -(-s * result.dx + c * result.dy)
    iyaw = -result.dyaw
    cy, sy = math.cos(yaw), math.sin(yaw)
    hx = x + cy * ix - sy * iy
    hy = y + sy * ix + cy * iy
    hyaw = math.atan2(math.sin(yaw + iyaw), math.cos(yaw + iyaw))
    return hx, hy, hyaw
