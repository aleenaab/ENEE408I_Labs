"""Robot motion: a dynamics model of the Burger, motion primitives, and the closed-loop controller.

The SAME controller code runs in two places:
  * on the robot, fed by /odom, producing /cmd_vel
  * inside the planner, fed by RobotSim, to predict where each candidate dodge will take the robot
so what the planner predicts is what the robot actually tries to do.

Segments (building blocks of a plan):
  Turn(angle)        rotate in place by a relative angle
  TurnTo(yaw)        rotate in place to an absolute yaw (odom)
  Drive(distance)    straight line along the heading at segment start (negative = reverse)
  Arc(v, w, t)       fixed velocities for t seconds
  GoTo(x, y)         drive to a point (odom), reversing if the point is behind
"""
import copy
import math
from dataclasses import dataclass

import numpy as np

from evader.geometry import wrap_angle


def _clamp(value, limit):
    return max(-limit, min(limit, value))


@dataclass
class RobotModel:
    """Burger dynamics, measured on our robot with tools/measure_dynamics.py (2026-12-04).
    Re-measure if the robot, battery or floor changes (same key names)."""
    v_max: float = 0.20            # m/s reached in practice (spec 0.22)
    w_max: float = 2.41            # rad/s reached in practice (spec 2.84): 90 deg in 0.65 s
    linear_accel: float = 0.6      # m/s^2 (also used as braking)
    angular_accel: float = 6.8     # rad/s^2
    linear_delay: float = 0.08     # s from /cmd_vel to the wheels responding
    angular_delay: float = 0.11
    radius: float = 0.11           # m, circle around base_footprint that contains the robot

    @classmethod
    def from_dict(cls, values):
        known = {k: float(v) for k, v in (values or {}).items()
                 if k in cls.__dataclass_fields__ and v is not None}
        return cls(**known)


@dataclass
class ControllerGains:
    k_turn: float = 3.0            # rad/s per rad of heading error when turning in place
    k_heading: float = 2.5         # heading-hold gain while driving
    turn_tol: float = 0.04         # rad
    drive_tol: float = 0.01        # m
    goto_tol: float = 0.03         # m
    min_w: float = 0.25            # rad/s, minimum turn rate (overcomes wheel deadband)
    min_v: float = 0.03            # m/s, minimum speed while a drive is unfinished
    goto_rotate_threshold: float = 0.35   # rad; larger heading errors turn in place first

    @classmethod
    def from_dict(cls, values):
        known = {k: float(v) for k, v in (values or {}).items() if k in cls.__dataclass_fields__}
        return cls(**known)


# --------------------------------------------------------------------------- #
# Simulated robot
# --------------------------------------------------------------------------- #
def _approach(current, target, max_step):
    diff = target - current
    return target if abs(diff) <= max_step else current + math.copysign(max_step, diff)


class RobotSim:
    """Commands take effect after a delay, then the speeds ramp at the acceleration limits."""

    def __init__(self, model, pose, v=0.0, w=0.0, t=0.0):
        self.m = model
        self.x, self.y, self.yaw = (float(p) for p in pose)
        self.v, self.w, self.t = float(v), float(w), float(t)
        # Assume whatever we are doing now was commanded a while ago.
        self.history = [(t - 10.0, self.v, self.w)]

    @property
    def pose(self):
        return (self.x, self.y, self.yaw)

    def command(self, v, w):
        self.history.append((self.t, _clamp(v, self.m.v_max), _clamp(w, self.m.w_max)))

    def _delayed(self, delay, index):
        cutoff = self.t - delay + 1e-9
        for entry in reversed(self.history):
            if entry[0] <= cutoff:
                return entry[index]
        return self.history[0][index]

    def step(self, dt):
        target_v = self._delayed(self.m.linear_delay, 1)
        target_w = self._delayed(self.m.angular_delay, 2)
        self.v = _approach(self.v, target_v, self.m.linear_accel * dt)
        self.w = _approach(self.w, target_w, self.m.angular_accel * dt)
        mid = self.yaw + 0.5 * self.w * dt
        self.x += self.v * math.cos(mid) * dt
        self.y += self.v * math.sin(mid) * dt
        self.yaw = wrap_angle(self.yaw + self.w * dt)
        self.t += dt
        keep_after = self.t - max(self.m.linear_delay, self.m.angular_delay) - 0.5
        while len(self.history) > 2 and self.history[1][0] < keep_after:
            self.history.pop(0)


# --------------------------------------------------------------------------- #
# Segments
# --------------------------------------------------------------------------- #
class Segment:
    label = "segment"

    def start(self, pose, t):
        pass

    def command(self, pose, vel, t, model, gains):
        """Returns (v, w, done)."""
        raise NotImplementedError


class TurnTo(Segment):
    label = "turn_to"

    def __init__(self, yaw):
        self.target = float(yaw)

    def command(self, pose, vel, t, model, gains):
        err = wrap_angle(self.target - pose[2])
        if abs(err) < gains.turn_tol:
            return 0.0, 0.0, True
        # Brake early enough to stop on target, accounting for the command delay.
        remaining = max(abs(err) - abs(vel[1]) * model.angular_delay, 0.0)
        speed = min(gains.k_turn * abs(err), model.w_max, math.sqrt(2.0 * model.angular_accel * remaining))
        speed = max(speed, gains.min_w)
        return 0.0, math.copysign(speed, err), False


class Turn(TurnTo):
    label = "turn"

    def __init__(self, angle):
        super().__init__(0.0)
        self.angle = float(angle)

    def start(self, pose, t):
        self.target = wrap_angle(pose[2] + self.angle)


class Drive(Segment):
    label = "drive"

    def __init__(self, distance):
        self.distance = float(distance)
        self.p0 = self.u = None
        self.yaw0 = 0.0

    def start(self, pose, t):
        self.p0 = np.array(pose[:2], dtype=float)
        self.yaw0 = pose[2]
        self.u = np.array([math.cos(self.yaw0), math.sin(self.yaw0)])

    def command(self, pose, vel, t, model, gains):
        sign = 1.0 if self.distance >= 0 else -1.0
        progress = sign * float((np.array(pose[:2]) - self.p0) @ self.u)
        remaining = abs(self.distance) - progress
        if remaining <= gains.drive_tol:
            return 0.0, 0.0, True
        effective = max(remaining - abs(vel[0]) * model.linear_delay, 0.0)
        speed = min(model.v_max, math.sqrt(2.0 * model.linear_accel * effective))
        speed = max(speed, gains.min_v)
        w = _clamp(gains.k_heading * wrap_angle(self.yaw0 - pose[2]), 0.5 * model.w_max)
        return sign * speed, w, False


class Arc(Segment):
    label = "arc"

    def __init__(self, v, w, duration):
        self.v, self.w, self.duration = float(v), float(w), float(duration)
        self.t0 = 0.0

    def start(self, pose, t):
        self.t0 = t

    def command(self, pose, vel, t, model, gains):
        if t - self.t0 >= self.duration:
            return 0.0, 0.0, True
        return self.v, self.w, False


class GoTo(Segment):
    label = "goto"

    def __init__(self, x, y, allow_reverse=True):
        self.goal = np.array([x, y], dtype=float)
        self.allow_reverse = allow_reverse

    def command(self, pose, vel, t, model, gains):
        delta = self.goal - np.array(pose[:2])
        dist = float(np.hypot(*delta))
        if dist < gains.goto_tol:
            return 0.0, 0.0, True
        err = wrap_angle(math.atan2(delta[1], delta[0]) - pose[2])
        direction = 1.0
        if self.allow_reverse and abs(err) > math.pi / 2:
            err = wrap_angle(err + math.pi)
            direction = -1.0
        if abs(err) > gains.goto_rotate_threshold:
            w = math.copysign(max(min(gains.k_turn * abs(err), model.w_max), gains.min_w), err)
            return 0.0, w, False
        effective = max(dist - abs(vel[0]) * model.linear_delay - gains.goto_tol, 0.0)
        speed = min(model.v_max, math.sqrt(2.0 * model.linear_accel * effective)) * math.cos(err)
        speed = max(speed, gains.min_v)
        return direction * speed, _clamp(gains.k_heading * err, model.w_max), False


class PlanExecutor:
    """Runs a list of segments one after another."""

    def __init__(self, segments, model, gains, name=""):
        self.segments = list(segments)
        self.model, self.gains = model, gains
        self.name = name
        self.index = 0
        self.started = False

    @property
    def done(self):
        return self.index >= len(self.segments)

    def step(self, pose, vel, t):
        for _ in range(len(self.segments) + 1):
            if self.done:
                return 0.0, 0.0, True
            seg = self.segments[self.index]
            if not self.started:
                seg.start(pose, t)
                self.started = True
            v, w, finished = seg.command(pose, vel, t, self.model, self.gains)
            if not finished:
                return _clamp(v, self.model.v_max), _clamp(w, self.model.w_max), False
            self.index += 1
            self.started = False
        return 0.0, 0.0, True


def simulate(executor, model, pose, vel, t0, horizon, dt):
    """Predict a plan: (times, poses (K x 3), done_time or None). The executor is copied, not changed."""
    ex = copy.deepcopy(executor)
    sim = RobotSim(model, pose, vel[0], vel[1], t0)
    n = int(round(horizon / dt)) + 1
    times = t0 + dt * np.arange(n)
    poses = np.empty((n, 3))
    done_time = None
    for k in range(n):
        poses[k] = sim.pose
        v, w, done = ex.step(sim.pose, (sim.v, sim.w), sim.t)
        if done and done_time is None:
            done_time = sim.t
        sim.command(v, w)
        sim.step(dt)
    return times, poses, done_time
