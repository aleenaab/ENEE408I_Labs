"""Threat assessment: will a tracked ball come too close to the robot, and when?

For each moving track we roll its state forward (constant velocity, optional rolling
friction) and compare the distance to the robot with a danger radius:

    danger(t) = robot radius + ball radius + margin + min(k * sigma(t), max_inflation)

sigma(t) is the 1-sigma position uncertainty of the prediction at time t (it grows with t
because the velocity is uncertain). Inflating by it turns the predicted line into the
proposal's "danger corridor": the less sure we are, the wider the berth.
"""
import math
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from evader import tracking


@dataclass
class ThreatParams:
    robot_radius: float = 0.11
    ball_radius: float = 0.11
    margin: float = 0.05           # m of extra clearance we want
    k_sigma: float = 2.0           # inflate by this many sigmas of sideways prediction uncertainty ...
    max_inflation: float = 0.15    # ... but never more than this (m)
    horizon: float = 5.0           # s to look ahead
    dt: float = 0.05               # s, prediction step (same as the planner's)
    friction_decel: float = 0.0    # m/s^2 rolling deceleration (0 = assume it keeps rolling; safest)
    min_speed: float = 0.15        # m/s, slower balls are not threats

    @classmethod
    def from_dict(cls, values):
        known = {k: float(v) for k, v in (values or {}).items() if k in cls.__dataclass_fields__}
        return cls(**known)

    def danger_radius(self, sigma):
        return self.robot_radius + self.ball_radius + self.margin + np.minimum(self.k_sigma * sigma,
                                                                                self.max_inflation)


@dataclass
class TrackState:
    """A ball track as the brain sees it (odom frame)."""
    id: int
    x: np.ndarray                  # [px, py, vx, vy]
    p: np.ndarray                  # 4x4 covariance
    t: float                       # time the state refers to
    moving: bool = True
    confirmed: bool = True
    age: float = 1e9               # s since the track started
    sources: int = 3               # bitmask: 1 camera, 2 LiDAR (tracking.SOURCE_*)

    def at(self, t, accel_noise=0.2):
        """The same track predicted to time t."""
        dt = t - self.t
        if abs(dt) < 1e-9:
            return self
        f = tracking.transition(dt)
        return TrackState(self.id, f @ self.x, f @ self.p @ f.T + tracking.process_noise(dt, accel_noise),
                          t, self.moving, self.confirmed, self.age + dt, self.sources)

    @property
    def speed(self):
        return float(np.hypot(self.x[2], self.x[3]))

    @property
    def speed_sigma(self):
        s = self.speed
        if s < 1e-9:
            return float(np.sqrt(0.5 * (self.p[2, 2] + self.p[3, 3])))
        u = self.x[2:] / s
        return float(np.sqrt(max(u @ self.p[2:, 2:] @ u, 0.0)))


def predict_ball(track, times, friction_decel=0.0):
    """Predicted centre positions (K x 2) and 1-sigma SIDEWAYS uncertainty (K,) at times relative to track.t.

    Sideways (perpendicular to the ball's velocity) is what decides whether the ball misses;
    along-track uncertainty only shifts *when* it arrives. For a ball that is barely moving
    the direction is meaningless, so the largest eigenvalue is used instead.
    """
    times = np.asarray(times, dtype=float)
    p, v = track.x[:2], track.x[2:]
    speed = float(np.hypot(*v))
    if friction_decel > 0.0 and speed > 1e-6:
        t_stop = speed / friction_decel
        te = np.minimum(times, t_stop)
        travelled = speed * te - 0.5 * friction_decel * te ** 2
        positions = p + np.outer(travelled, v / speed)
    else:
        te = times
        positions = p + np.outer(times, v)
    # Position covariance at time t: [I tI] P [I tI]^T; take its largest eigenvalue (conservative).
    pp, pv, vv = track.p[:2, :2], track.p[:2, 2:], track.p[2:, 2:]
    a = pp[0, 0] + 2 * te * pv[0, 0] + te ** 2 * vv[0, 0]
    c = pp[1, 1] + 2 * te * pv[1, 1] + te ** 2 * vv[1, 1]
    b = pp[0, 1] + te * (pv[0, 1] + pv[1, 0]) + te ** 2 * vv[0, 1]
    if speed > 0.05:
        nx, ny = -v[1] / speed, v[0] / speed
        lam = a * nx * nx + 2 * b * nx * ny + c * ny * ny
    else:
        lam = 0.5 * (a + c) + np.sqrt(np.maximum(0.25 * (a - c) ** 2 + b ** 2, 0.0))
    return positions, np.sqrt(np.maximum(lam, 0.0))


@dataclass
class Threat:
    track_id: int
    is_threat: bool
    time_to_impact: float = math.inf     # s until the ball enters the danger radius
    miss_distance: float = math.inf      # closest predicted centre-to-centre distance (m)
    time_of_closest: float = math.inf
    speed: float = 0.0
    side: int = 0                        # +1: robot is left of the ball's path, -1: right


def assess(track, robot_xy, params, friction_decel=None):
    """Threat posed by one track to a robot standing at robot_xy."""
    decel = params.friction_decel if friction_decel is None else friction_decel
    speed = track.speed
    if not track.moving or speed < params.min_speed:
        return Threat(track.id, False, speed=speed)
    times = np.arange(0.0, params.horizon + 1e-9, params.dt)
    positions, sigma = predict_ball(track, times, decel)
    dist = np.hypot(positions[:, 0] - robot_xy[0], positions[:, 1] - robot_xy[1])
    inside = dist < params.danger_radius(sigma)
    k_min = int(np.argmin(dist))
    u = track.x[2:] / speed
    rel = np.asarray(robot_xy) - track.x[:2]
    side = 1 if u[0] * rel[1] - u[1] * rel[0] >= 0 else -1
    threat = Threat(track.id, bool(inside.any()), miss_distance=float(dist[k_min]),
                    time_of_closest=float(times[k_min]), speed=speed, side=side)
    if threat.is_threat:
        threat.time_to_impact = float(times[int(np.argmax(inside))])
    return threat


def most_urgent(threats) -> Optional[Threat]:
    real = [t for t in threats if t.is_threat]
    return min(real, key=lambda t: t.time_to_impact) if real else None


def path_comes_near_segment(track, a, b, radius, horizon, dt=0.05, friction_decel=0.0):
    """True if the track's predicted path passes within `radius` of segment a-b (e.g. the way home)."""
    times = np.arange(0.0, horizon + 1e-9, dt)
    positions, _ = predict_ball(track, times, friction_decel)
    a, b = np.asarray(a, float), np.asarray(b, float)
    ab = b - a
    denom = float(ab @ ab)
    if denom < 1e-9:
        d = np.hypot(*(positions - a).T)
    else:
        s = np.clip((positions - a) @ ab / denom, 0.0, 1.0)
        d = np.hypot(*(positions - (a + np.outer(s, ab))).T)
    return bool(np.any(d < radius))
