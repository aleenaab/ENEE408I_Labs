"""Escape planner: pick the dodge that keeps the robot safely away from every predicted ball.

Instead of a full costmap we try ~25 short motion primitives (drive straight, turn then
drive, arcs, or just stop), simulate each with the measured robot dynamics and the same
controller that will execute it, and check every 50 ms of the predicted motion against:

  * every moving ball's predicted position at that same time (inflated by its uncertainty)
  * the current LiDAR points (walls, furniture, people) - the swept robot must keep clear
  * a leash: the end point must stay within `leash` metres of home

Feasible plans are scored (ball clearance, obstacle clearance, short duration, close to
home) and the best one wins. If none is feasible the brain switches to DEFEND and uses the
plan that keeps the most distance from the ball.

Simulations from rest are cached in the robot frame and just rotated/translated, which
keeps planning cheap enough for the Pi.
"""
import copy
import math
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from evader import motion, threat


@dataclass
class PlannerParams:
    drive_distances: List[float] = field(default_factory=lambda: [0.25, 0.35, 0.5, 0.65])
    turn_angles_deg: List[float] = field(default_factory=lambda: [45.0, 90.0])
    turn_drive_distances: List[float] = field(default_factory=lambda: [0.3, 0.45])
    arc_durations: List[float] = field(default_factory=lambda: [1.5, 2.5])
    arc_turn_fraction: float = 0.6     # arc turn rate as a fraction of w_max
    dt: float = 0.05
    max_horizon: float = 5.0           # s simulated per candidate
    after_impact: float = 0.7          # s simulated beyond the latest time to impact
    ball_horizon: float = 6.0          # s the balls are followed; after its plan the robot is assumed to stay
                                       # put, so retreating along the ball's path is not mistaken for safe
    obstacle_margin: float = 0.05      # m between the robot circle and any LiDAR point
    ball_point_exclusion: float = 0.25 # m around each ball's position: LiDAR points there are the ball itself
    leash: float = 1.0                 # m, max distance of a plan's end point from home
    clearance_cap: float = 0.3         # m, clearance beyond this earns no extra score
    w_ball: float = 2.0                # prefer a robust margin over a quick, marginal dodge
    w_static: float = 0.5
    w_time: float = 0.1
    w_home: float = 0.3
    relevance_distance: float = 1.0    # m: only balls predicted to pass closer than this are simulated
    max_obstacle_points: int = 240     # LiDAR points used for clearance (subsampled; Pi CPU budget)
    continue_bonus: float = 0.05       # score/clearance bonus for sticking with the plan in progress
    reverse_contact_margin: float = 0.05  # once a dodge has a direction, only change it if every plan going
                                          # that way is predicted to come closer than this to the ball
                                          # (body to body). Early ball-direction estimates wobble by ~0.3 m
                                          # at the robot; without commitment the robot flips back and forth.

    @classmethod
    def from_dict(cls, values):
        known = {}
        for k, v in (values or {}).items():
            if k in cls.__dataclass_fields__:
                default = getattr(cls(), k)
                known[k] = [float(x) for x in v] if isinstance(default, list) else type(default)(v)
        return cls(**known)


@dataclass
class Plan:
    name: str
    executor: motion.PlanExecutor
    times: np.ndarray                  # absolute times
    poses: np.ndarray                  # K x 3 predicted robot poses (odom)
    done_time: Optional[float]
    ball_clearance: float              # min over time of distance-to-ball minus danger radius (m)
    static_clearance: float            # min distance from the robot edge to a LiDAR point (m)
    home_distance: float               # end point to home (m)
    feasible: bool
    score: float
    reason: str = ""
    contact_clearance: float = math.inf  # min predicted gap between robot and ball bodies, no margins (m)

    @property
    def end_pose(self):
        return self.poses[-1]


def candidate_segments(model, params):
    """(name, segments) for every primitive we consider."""
    cands = [("stop", [])]
    for d in params.drive_distances:
        cands.append(("forward_%.2f" % d, [motion.Drive(d)]))
        cands.append(("back_%.2f" % d, [motion.Drive(-d)]))
    for a in params.turn_angles_deg:
        for sign, side in ((1, "left"), (-1, "right")):
            for d in params.turn_drive_distances:
                cands.append(("turn_%s%d_forward_%.2f" % (side, a, d),
                              [motion.Turn(sign * math.radians(a)), motion.Drive(d)]))
    w = params.arc_turn_fraction * model.w_max
    for duration in params.arc_durations:
        for v_sign, vname in ((1, "forward"), (-1, "back")):
            for w_sign, wname in ((1, "left"), (-1, "right")):
                cands.append(("arc_%s_%s_%.1fs" % (vname, wname, duration),
                              [motion.Arc(v_sign * model.v_max, w_sign * w, duration)]))
    return cands


class EscapePlanner:
    def __init__(self, model, gains, threat_params, params=None):
        self.model, self.gains = model, gains
        self.tp = threat_params
        self.params = params or PlannerParams()
        self.candidates = candidate_segments(model, self.params)
        self._cache = {}
        self._warm = []                  # (vb, wb) buckets pre-computed by warm_up()

    # ------------------------------------------------------------------ #
    V_STEP, W_STEP = 0.04, 0.3        # start-velocity buckets for the trajectory cache

    def _cached_trajectory(self, name, segments, horizon, vel):
        """Robot-frame simulation from the origin at a (bucketed) start velocity, cached.

        During a dodge the robot is nearly always at rest or at a steady top speed, so a
        handful of buckets covers almost every replan.
        """
        vb, wb = int(round(vel[0] / self.V_STEP)), int(round(vel[1] / self.W_STEP))
        key = (name, vb, wb, round(horizon, 2))
        if key not in self._cache and self._warm:
            # Mid-acceleration speeds are not pre-computed. Re-simulating ~25 moves would take
            # ~0.3 s on the Pi, so start from the nearest pre-computed speed instead
            # (<= ~0.05 m/s or ~0.5 rad/s off for a fraction of a second: about 1 cm).
            vb, wb = min(self._warm, key=lambda b: ((b[0] - vb) * self.V_STEP / self.model.v_max) ** 2 +
                         ((b[1] - wb) * self.W_STEP / self.model.w_max) ** 2)
            key = (name, vb, wb, round(horizon, 2))
        if key not in self._cache:
            if len(self._cache) > 5000:
                self._cache.clear()
            ex = motion.PlanExecutor(copy.deepcopy(segments), self.model, self.gains, name)
            times, poses, done = motion.simulate(ex, self.model, (0.0, 0.0, 0.0),
                                                 (vb * self.V_STEP, wb * self.W_STEP), 0.0, horizon,
                                                 self.params.dt)
            self._cache[key] = (times, poses, done)
        return self._cache[key]

    def warm_up(self):
        """Pre-compute the common trajectories (at rest, full speed forward/back) for every horizon.
        Call once at startup so the first dodge does not pay for an empty cache."""
        horizons = np.arange(1.0, self.params.max_horizon + 1e-9, 0.5)
        v = self.model.v_max
        w, wa = self.model.w_max, self.params.arc_turn_fraction * self.model.w_max
        velocities = ([(s * f * v, 0.0) for f in (0.5, 1.0) for s in (1, -1)] + [(0.0, 0.0)] +
                      [(0.0, s * w) for s in (1, -1)] +                       # turning in place
                      [(sv * v, sw * wa) for sv in (1, -1) for sw in (1, -1)])  # arcs
        self._warm = []
        for horizon in horizons:
            for vel in velocities:
                for name, segments in self.candidates:
                    self._cached_trajectory(name, segments, float(horizon), vel)
        self._warm = sorted({(int(round(v_ / self.V_STEP)), int(round(w_ / self.W_STEP))) for v_, w_ in velocities})
        return len(self._cache)

    def predict(self, executor, pose, vel, now, horizon, segments=None, name=""):
        """Predicted (times, poses, done_time) of an executor started now from pose/vel."""
        if segments is not None:
            times, rel, done = self._cached_trajectory(name, segments, horizon, vel)
            c, s = math.cos(pose[2]), math.sin(pose[2])
            poses = np.empty_like(rel)
            poses[:, 0] = pose[0] + c * rel[:, 0] - s * rel[:, 1]
            poses[:, 1] = pose[1] + s * rel[:, 0] + c * rel[:, 1]
            poses[:, 2] = np.arctan2(np.sin(rel[:, 2] + pose[2]), np.cos(rel[:, 2] + pose[2]))
            return times + now, poses, (None if done is None else done + now)
        return motion.simulate(executor, self.model, pose, vel, now, horizon, self.params.dt)

    def horizon_for(self, threats):
        latest = max([t.time_to_impact for t in threats if math.isfinite(t.time_to_impact)] or [2.0])
        horizon = min(self.params.max_horizon, latest + self.params.after_impact + 1.0)
        return math.ceil(horizon * 2.0) / 2.0          # 0.5 s steps keep the trajectory cache small

    # ------------------------------------------------------------------ #
    def evaluate(self, name, executor, times, poses, done_time, balls, obstacles, home_xy):
        """Score one predicted robot motion against predicted balls and LiDAR obstacles."""
        p = self.params
        ball_clear = contact = math.inf
        bodies = self.tp.robot_radius + self.tp.ball_radius
        for positions, danger in balls:
            k = len(positions)
            robot = poses[:k, :2]
            if len(robot) < k:                       # robot rests at its final pose after the plan
                robot = np.vstack([robot, np.repeat(poses[-1:, :2], k - len(robot), axis=0)])
            dist = np.hypot(robot[:, 0] - positions[:, 0], robot[:, 1] - positions[:, 1])
            ball_clear = min(ball_clear, float(np.min(dist - danger)))
            contact = min(contact, float(np.min(dist)) - bodies)
        static_clear = math.inf
        if obstacles is not None and len(obstacles):
            sampled = poses[::2, :2]
            # only points the robot could reach matter
            reach = np.hypot(*(obstacles - poses[0, :2]).T) < 1.5
            pts = obstacles[reach]
            if len(pts):
                d = np.sqrt(((sampled[:, None, :] - pts[None, :, :]) ** 2).sum(-1))
                static_clear = float(d.min()) - self.model.radius
        home_dist = float(np.hypot(*(poses[-1, :2] - home_xy))) if home_xy is not None else 0.0
        duration = (done_time - times[0]) if done_time is not None else (times[-1] - times[0])

        reason = ""
        if ball_clear <= 0.0:
            reason = "ball"
        elif static_clear <= p.obstacle_margin:
            reason = "obstacle"
        elif home_xy is not None and home_dist > p.leash:
            reason = "leash"
        feasible = reason == ""
        score = (p.w_ball * min(ball_clear, p.clearance_cap) + p.w_static * min(static_clear, p.clearance_cap)
                 - p.w_time * duration - p.w_home * home_dist)
        return Plan(name, executor, times, poses, done_time, ball_clear, static_clear, home_dist,
                    feasible, score, reason, contact)

    def ball_predictions(self, tracks, now, horizon, relevant=None):
        """[(positions, danger radii)] on the planner's time grid for every moving track
        (only those whose id is in `relevant`, if given)."""
        times = np.arange(0.0, horizon + 1e-9, self.params.dt)
        out = []
        for track in tracks:
            if not track.moving or track.speed < self.tp.min_speed:
                continue
            if relevant is not None and track.id not in relevant:
                continue
            positions, sigma = threat.predict_ball(track.at(now), times, self.tp.friction_decel)
            out.append((positions, self.tp.danger_radius(sigma)))
        return out

    def obstacle_points(self, scan_odom, tracks, now):
        """LiDAR points minus the ones that belong to the balls themselves."""
        if scan_odom is None or not len(scan_odom):
            return None
        keep = np.ones(len(scan_odom), dtype=bool)
        for track in tracks:
            pos = track.at(now).x[:2]
            keep &= np.hypot(*(scan_odom - pos).T) > self.tp.ball_radius + self.params.ball_point_exclusion
        pts = scan_odom[keep]
        if len(pts) > self.params.max_obstacle_points:
            pts = pts[np.linspace(0, len(pts) - 1, self.params.max_obstacle_points).astype(int)]
        return pts

    def relevant_ids(self, threats):
        return {t.track_id for t in threats if t.miss_distance < self.params.relevance_distance}

    def plan(self, pose, vel, now, tracks, threats, scan_odom, home_xy, current=None, prefer_vector=None,
             allow_reverse=True):
        """Evaluate all candidates (and the plan in progress, if any). Returns (best, all_plans)."""
        horizon = self.horizon_for(threats)
        balls = self.ball_predictions(tracks, now, max(horizon, self.params.ball_horizon),
                                      self.relevant_ids(threats))
        obstacles = self.obstacle_points(scan_odom, tracks, now)
        plans = []
        if current is not None:
            times, poses, done = motion.simulate(current, self.model, pose, vel, now, horizon, self.params.dt)
            plans.append(self.evaluate("continue:" + current.name, current, times, poses, done, balls,
                                       obstacles, home_xy))
        for name, segments in self.candidates:
            ex = motion.PlanExecutor(copy.deepcopy(segments), self.model, self.gains, name)
            times, poses, done = self.predict(ex, pose, vel, now, horizon, segments, name)
            plans.append(self.evaluate(name, ex, times, poses, done, balls, obstacles, home_xy))
        return self.choose(plans, pose, prefer_vector, allow_reverse), plans

    @staticmethod
    def displacement(plan, pose):
        return plan.poses[-1, :2] - np.asarray(pose[:2], float)

    def _same_way(self, plan, pose, vec):
        """Plan keeps moving along the committed escape direction (within ~60 degrees).
        Plans that barely move (e.g. "stop") do NOT count: once a dodge has started, standing
        still is a change of mind, and it would otherwise always win on being quick."""
        d = self.displacement(plan, pose)
        n = float(np.hypot(*d))
        return n >= 0.05 and float(d @ vec) >= 0.5 * n

    def choose(self, plans, pose, prefer_vector=None, allow_reverse=True):
        """Pick a plan. With a committed escape direction (unit vector in odom), stick to it:

        1. best feasible plan that keeps going that way
        2. else the same-way plan with the most clearance, if none of them is predicted to touch the ball
        3. else, only if allow_reverse (the robot has barely started moving) and every same-way plan
           is predicted to touch the ball: switch to the best feasible plan in any direction
        4. else: the same-way plan with the most clearance (best effort)
        Early ball-direction estimates wobble by ~0.3 m at the robot. On a robot this slow, reversing
        costs more than it gains, so in simulation "keep going" beat "follow the latest estimate".
        """
        def bonus(p):
            return self.params.continue_bonus if p.name.startswith("continue:") else 0.0

        def by_score(ps):
            return max(ps, key=lambda p: p.score + bonus(p))

        def by_clearance(ps):
            return max(ps, key=lambda p: (p.ball_clearance + bonus(p), p.static_clearance))

        feasible = [p for p in plans if p.feasible]
        vec = None if prefer_vector is None else np.asarray(prefer_vector, float)
        if vec is None or not np.any(vec):
            return by_score(feasible) if feasible else by_clearance(plans)
        same = [p for p in plans if self._same_way(p, pose, vec)]
        same_feasible = [p for p in same if p.feasible]
        if same_feasible:
            return by_score(same_feasible)
        same_safe = [p for p in same if p.contact_clearance > self.params.reverse_contact_margin]
        if same_safe:
            return by_clearance(same_safe)
        if allow_reverse and feasible and all(p.contact_clearance < 0.0 for p in same):
            return by_score(feasible)
        return by_clearance(same or plans)

    def check(self, executor, pose, vel, now, tracks, threats, scan_odom, home_xy):
        """Re-evaluate only the plan in progress (cheap; used every replan cycle)."""
        horizon = self.horizon_for(threats)
        times, poses, done = motion.simulate(executor, self.model, pose, vel, now, horizon, self.params.dt)
        return self.evaluate("continue:" + executor.name, executor, times, poses, done,
                             self.ball_predictions(tracks, now, max(horizon, self.params.ball_horizon),
                                                   self.relevant_ids(threats)),
                             self.obstacle_points(scan_odom, tracks, now), home_xy)
