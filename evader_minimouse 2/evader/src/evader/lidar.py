"""LiDAR ball detection: background subtraction in the odom frame + clustering (numpy, no ROS).

Pipeline (one scan):
    scan_to_points(...)                      -> per-beam angle, range, validity, xy in the sensor frame
    BackgroundGrid.foreground(points_odom)   -> which beams hit something that was not there before
    cluster_beams(...)                       -> runs of neighbouring foreground beams
    fit_ball(...)                            -> ball centre for runs that look like the ball

Why the background lives in the odom frame: the robot moves during a dodge, so a
"reference scan" in the sensor frame would stop matching. Walls and furniture stay
in the same odom cells no matter where the robot is.

The ball is only visible if it is taller than the scan plane (~0.18 m on a Burger).
"""
import math
from dataclasses import dataclass
from typing import List

import numpy as np


@dataclass
class LidarParams:
    grid_resolution: float = 0.05     # m per background cell
    grid_size: float = 12.0           # m, side of the square grid centred on where the robot started
    background_dilate: int = 1        # cells of padding around background hits (absorbs noise/drift)
    motion_dilate: int = 2            # padding used while the robot turns/drives fast (residual smear)
    reference_scans: int = 25         # scans in the initial background (robot still, area clear; ~3 s at 9 Hz)
    # Things that stay put become background. Each cell keeps a decaying hit score
    # (score = learn_decay * score + hit); at learn_score it joins the background. Unlike a
    # "N scans in a row" rule this also absorbs flickering edges of furniture, while a rolling
    # ball (1-2 hits per cell) never gets near the threshold. learn_score 0 = never learn.
    learn_decay: float = 0.95
    learn_score: float = 4.0
    min_range: float = 0.22           # m; closer returns are usually the robot's own mounts/cables
    max_range: float = 3.5
    max_gap: float = 0.10             # m between neighbouring beams in one cluster (+ gap_sigmas * range noise)
    gap_sigmas: float = 3.0
    depth_sigmas: float = 2.0         # depth-spread allowance in units of range noise
    max_index_gap: int = 2            # beams that may be missing inside a cluster
    min_points: int = 2
    max_points: int = 40
    span_slack_beams: float = 2.5     # allowed extra angular span beyond the ball's true span, in beams
    min_span_fraction: float = 0.4    # cluster must cover at least this fraction of the ball's expected span
    depth_slack: float = 0.05         # m beyond the ball radius allowed for the cluster's depth spread
    range_sigma_base: float = 0.015   # m
    range_sigma_rel: float = 0.02     # fraction of range (LDS-01 spec is +-5% at 0.5-3.5 m)
    bearing_sigma_deg: float = 0.6

    @classmethod
    def from_dict(cls, values):
        known = {}
        for key, value in (values or {}).items():
            if key in cls.__dataclass_fields__:
                kind = type(getattr(cls, key))
                known[key] = kind(value)
        return cls(**known)


# --------------------------------------------------------------------------- #
# Scan -> points
# --------------------------------------------------------------------------- #
def scan_to_points(ranges, angle_min, angle_increment, range_min, range_max, params):
    """Angles, ranges, valid mask and xy (sensor frame, NaN where invalid) for every beam."""
    r = np.asarray(ranges, dtype=float)
    angles = angle_min + angle_increment * np.arange(r.size)
    lo = max(range_min, params.min_range)
    hi = min(range_max, params.max_range) if range_max > 0 else params.max_range
    valid = np.isfinite(r) & (r >= lo) & (r <= hi)
    xy = np.full((r.size, 2), np.nan)
    xy[valid, 0] = r[valid] * np.cos(angles[valid])
    xy[valid, 1] = r[valid] * np.sin(angles[valid])
    return angles, r, valid, xy


def deskew_to_frame(xy, pose0, pose1, fraction):
    """Like to_frame, but each beam gets its own pose, interpolated between pose0 (first beam)
    and pose1 (last beam) by `fraction` (0..1 per beam). Removes the smear a turning robot
    puts into one 360 deg scan (at 2.4 rad/s the robot turns ~15 deg during a 0.1 s scan)."""
    f = np.asarray(fraction, dtype=float)
    dyaw = math.atan2(math.sin(pose1[2] - pose0[2]), math.cos(pose1[2] - pose0[2]))
    x = pose0[0] + f * (pose1[0] - pose0[0])
    y = pose0[1] + f * (pose1[1] - pose0[1])
    yaw = pose0[2] + f * dyaw
    c, s = np.cos(yaw), np.sin(yaw)
    out = np.empty_like(xy)
    out[:, 0] = c * xy[:, 0] - s * xy[:, 1] + x
    out[:, 1] = s * xy[:, 0] + c * xy[:, 1] + y
    return out


def to_frame(xy, x, y, yaw):
    """Rotate/translate 2D points by a pose (x, y, yaw)."""
    c, s = math.cos(yaw), math.sin(yaw)
    out = np.empty_like(xy)
    out[:, 0] = c * xy[:, 0] - s * xy[:, 1] + x
    out[:, 1] = s * xy[:, 0] + c * xy[:, 1] + y
    return out


# --------------------------------------------------------------------------- #
# Background
# --------------------------------------------------------------------------- #
def _dilate(mask, k):
    """Binary dilation by a (2k+1)^2 square using array shifts (no scipy needed)."""
    if k <= 0:
        return mask.copy()
    out = mask.copy()
    rows, cols = mask.shape
    for dy in range(-k, k + 1):
        for dx in range(-k, k + 1):
            if dx == 0 and dy == 0:
                continue
            src = mask[max(0, -dy):rows - max(0, dy), max(0, -dx):cols - max(0, dx)]
            out[max(0, dy):rows - max(0, -dy), max(0, dx):cols - max(0, -dx)] |= src
    return out


class BackgroundGrid:
    """Static-world occupancy in the odom frame."""

    def __init__(self, center_xy, params):
        self.params = params
        self.res = params.grid_resolution
        self.n = int(math.ceil(params.grid_size / self.res))
        self.origin = np.asarray(center_xy, dtype=float) - 0.5 * self.n * self.res
        self.hits = np.zeros((self.n, self.n), dtype=bool)        # raw background cells
        self.background = np.zeros((self.n, self.n), dtype=bool)  # dilated
        self.background_wide = np.zeros((self.n, self.n), dtype=bool)  # dilated more (robot moving)
        self.score = np.zeros((self.n, self.n), dtype=np.float32)
        self.reference_count = 0

    @property
    def ready(self):
        return self.reference_count >= self.params.reference_scans

    def cells(self, pts):
        """Integer cell indices and an inside-the-grid mask for odom points (NaNs are outside)."""
        pts = np.asarray(pts, dtype=float).reshape(-1, 2)
        finite = np.all(np.isfinite(pts), axis=1)
        idx = np.zeros((len(pts), 2))
        idx[finite] = np.floor((pts[finite] - self.origin) / self.res)
        inside = finite & np.all((idx >= 0) & (idx < self.n), axis=1)
        idx = np.where(inside[:, None], idx, 0).astype(int)
        return idx[:, 0], idx[:, 1], inside

    def _rebuild(self):
        self.background = _dilate(self.hits, self.params.background_dilate)
        self.background_wide = _dilate(self.hits, max(self.params.motion_dilate, self.params.background_dilate))

    def add_reference(self, pts):
        ix, iy, inside = self.cells(pts)
        self.hits[ix[inside], iy[inside]] = True
        self.reference_count += 1
        if self.ready:
            self._rebuild()

    def foreground(self, pts, wide=False):
        """True for points that land in a cell the static world never occupied.
        wide=True uses the extra padding (for scans taken while the robot moves fast)."""
        ix, iy, inside = self.cells(pts)
        grid = self.background_wide if wide else self.background
        fg = np.zeros(len(pts), dtype=bool)
        fg[inside] = ~grid[ix[inside], iy[inside]]
        return fg

    def learn(self, pts_fg):
        """Absorb things that stopped moving (a parked ball, a moved chair) into the background.

        Returns True if the background changed.
        """
        if self.params.learn_score <= 0:
            return False
        self.score *= self.params.learn_decay
        ix, iy, inside = self.cells(pts_fg)
        hit = np.zeros(self.score.shape, dtype=bool)
        hit[ix[inside], iy[inside]] = True
        self.score[hit] += 1.0
        new = hit & (self.score >= self.params.learn_score) & ~self.hits
        if not new.any():
            return False
        self.hits |= new
        self.score[new] = 0.0
        self._rebuild()
        return True


# --------------------------------------------------------------------------- #
# Clustering and ball fitting
# --------------------------------------------------------------------------- #
def range_sigma(rng, params):
    """Expected 1-sigma range noise at this distance."""
    return params.range_sigma_base + params.range_sigma_rel * rng


def _neighbours(i, j, xy, params):
    """Two foreground beams belong to the same object if they are close, allowing for range noise.

    Walls are already removed as background, so a generous gap does not glue the ball to a wall.
    """
    rng = 0.5 * (np.hypot(*xy[i]) + np.hypot(*xy[j]))
    return np.hypot(*(xy[i] - xy[j])) <= params.max_gap + params.gap_sigmas * range_sigma(rng, params)


def cluster_beams(beam_idx, xy, n_beams, params, wraps=True):
    """Group sorted foreground beam indices into clusters of neighbouring beams.

    Neighbours must be at most max_index_gap beams apart and close in space (see _neighbours).
    With wraps=True (a full 360 deg scan) the first and last clusters can join.
    """
    beam_idx = list(beam_idx)
    if not beam_idx:
        return []
    clusters = [[beam_idx[0]]]
    for i in beam_idx[1:]:
        prev = clusters[-1][-1]
        if i - prev <= params.max_index_gap + 1 and _neighbours(i, prev, xy, params):
            clusters[-1].append(i)
        else:
            clusters.append([i])
    if wraps and len(clusters) > 1:
        first, last = clusters[0], clusters[-1]
        if first[0] + n_beams - last[-1] <= params.max_index_gap + 1 and \
                _neighbours(first[0], last[-1], xy, params):
            clusters[0] = last + first
            clusters.pop()
    return clusters


@dataclass
class LidarBall:
    center: np.ndarray        # (2,) ball centre in the sensor frame
    range: float              # sensor -> centre
    bearing: float            # sensor frame
    n_points: int
    span: float               # angular span of the cluster (rad)
    covariance: np.ndarray    # (2, 2) in the sensor frame
    beam_index: float         # mean beam index (for per-beam timestamps)


@dataclass
class Rejected:
    points: np.ndarray
    reason: str


def _circular_mean(angles):
    return math.atan2(np.mean(np.sin(angles)), np.mean(np.cos(angles)))


def fit_ball(cluster, angles, ranges, xy, angle_increment, ball_radius, params):
    """LidarBall if this cluster looks like the ball, else Rejected (with the reason)."""
    idx = np.asarray(cluster)
    pts = xy[idx]
    n = len(idx)
    if n < params.min_points:
        return Rejected(pts, "too few points")
    if n > params.max_points:
        return Rejected(pts, "too many points")
    r = ranges[idx]
    a = angles[idx]

    # Initial centre: the closest surface point lies on the line to the centre, R in front of it.
    bearing = _circular_mean(a)
    centre_range = float(np.min(r)) + ball_radius
    if centre_range <= ball_radius:
        return Rejected(pts, "inside ball radius")

    inc = abs(angle_increment)
    true_span = 2.0 * math.asin(min(ball_radius / centre_range, 1.0))
    span = abs(math.atan2(math.sin(a[-1] - a[0]), math.cos(a[-1] - a[0])))
    if span > true_span + params.span_slack_beams * inc:
        return Rejected(pts, "too wide (%.0f deg)" % math.degrees(span))
    if span < params.min_span_fraction * true_span - inc:
        return Rejected(pts, "too narrow (%.1f deg)" % math.degrees(span))
    allowed_depth = ball_radius + params.depth_slack + params.depth_sigmas * range_sigma(centre_range, params)
    if float(np.max(r) - np.min(r)) > allowed_depth:
        return Rejected(pts, "too deep")

    centre = centre_range * np.array([math.cos(bearing), math.sin(bearing)])

    # With enough points, refine with a fixed-radius circle fit (Gauss-Newton).
    if n >= 4:
        c = centre.copy()
        for _ in range(10):
            d = pts - c
            dist = np.hypot(d[:, 0], d[:, 1])
            if np.any(dist < 1e-6):
                break
            residual = dist - ball_radius
            jac = -d / dist[:, None]
            step, *_ = np.linalg.lstsq(jac, -residual, rcond=None)
            c = c + step
            if np.hypot(*step) < 1e-4:
                break
        # Accept only if it stayed close and kept the ball behind its visible surface.
        if np.hypot(*(c - centre)) < 0.6 * ball_radius and np.hypot(*c) > np.min(r):
            centre = c

    rng = float(np.hypot(*centre))
    brg = math.atan2(centre[1], centre[0])
    sigma_r = params.range_sigma_base + params.range_sigma_rel * rng
    sigma_t = rng * math.radians(params.bearing_sigma_deg)
    u = centre / rng
    t = np.array([-u[1], u[0]])
    cov = sigma_r ** 2 * np.outer(u, u) + sigma_t ** 2 * np.outer(t, t)
    return LidarBall(center=centre, range=rng, bearing=brg, n_points=n, span=span,
                     covariance=cov, beam_index=float(np.mean(idx)))


def detect_balls(angles, ranges, xy, fg, angle_increment, ball_radius, params, wraps=True):
    """All ball-like clusters among foreground beams. Returns (balls, rejected)."""
    beam_idx = np.nonzero(fg)[0]
    balls: List[LidarBall] = []
    rejected: List[Rejected] = []
    n_beams = len(ranges)
    for cluster in cluster_beams(beam_idx, xy, n_beams, params, wraps):
        result = fit_ball(cluster, angles, ranges, xy, angle_increment, ball_radius, params)
        if isinstance(result, LidarBall):
            # Middle beam, correct even for clusters that wrap past index 0.
            length = (cluster[-1] - cluster[0]) % n_beams
            result.beam_index = float((cluster[0] + 0.5 * length) % n_beams)
            balls.append(result)
        else:
            rejected.append(result)
    return balls, rejected
