"""Closed-loop simulator for the evader (no ROS).

Real code under test:   tracking.MultiTracker  +  brain.EvaderBrain (threat, planner, controller, ICP)
Simulated around it:    a walled room, rolling balls, the robot (motion.RobotSim dynamics),
                        wheel odometry (optionally drifting), a sideways camera, and the LiDAR

Used by test/test_brain.py and tools/sim_dodge.py (dodge success rate vs ball speed).
The camera/LiDAR models are deliberately simple: noisy ball positions at the sensor's rate
and field of view, delivered after a latency. Real sensors will be worse in ways this does
not capture (lighting, occlusion, misdetections), so treat simulated success rates as an
upper bound.
"""
import math
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from evader import brain, motion, threat, tracking
from evader.geometry import wrap_angle


@dataclass
class SimBall:
    position: tuple
    velocity: tuple
    launch_time: float = 0.0
    radius: float = 0.11
    decel: float = 0.0            # rolling friction (m/s^2)

    def __post_init__(self):
        self.p = np.array(self.position, dtype=float)
        self.v = np.array(self.velocity, dtype=float)

    def active(self, t):
        return t >= self.launch_time


def aimed_ball(robot_xy, distance, bearing_deg, speed, miss=0.0, launch_time=2.0, radius=0.11, decel=0.0):
    """A ball starting `distance` m away at `bearing_deg` (odom), rolling at the robot.
    `miss` offsets the aim sideways (m)."""
    b = math.radians(bearing_deg)
    start = np.array(robot_xy) + distance * np.array([math.cos(b), math.sin(b)])
    direction = -np.array([math.cos(b), math.sin(b)])
    normal = np.array([-direction[1], direction[0]])
    start = start + miss * normal
    return SimBall(tuple(start), tuple(speed * direction), launch_time, radius, decel)


@dataclass
class SimConfig:
    room: tuple = (-2.0, 2.2, -1.8, 3.4)          # xmin, xmax, ymin, ymax of the walls
    obstacles: List[tuple] = field(default_factory=list)   # static circles (x, y, r)
    physics_dt: float = 1.0 / 60.0
    brain_rate: float = 20.0
    camera_yaw: float = math.pi / 2               # sideways stance: camera looks left (used if camera_yaws empty)
    camera_yaws: List[float] = field(default_factory=list)   # several cameras, e.g. [0, pi] = front + back
    camera_hfov_deg: float = 60.0
    camera_range: float = 4.0
    camera_rate: float = 30.0
    camera_rel_noise: float = 0.03                # along line of sight, fraction of range
    camera_tan_noise: float = 0.01                # m across
    camera_latency: float = 0.06
    lidar_ball: bool = True                       # False = LiDAR does not detect balls (cameras only)
    lidar_rate: float = 5.0
    lidar_range: float = 3.5
    lidar_ball_noise: float = 0.03
    lidar_latency: float = 0.2
    scan_noise: float = 0.01
    contact_radius: float = 0.10                  # m, robot body for "was it hit" (Burger is ~0.14 x 0.18)
    odom_scale_error: float = 0.0                 # e.g. 0.02 = odometry overestimates distance by 2 %
    odom_yaw_error: float = 0.0
    seed: int = 0


@dataclass
class SimResult:
    hit: bool
    min_gap: float                  # min over time of (distance - contact radius - ball radius), m
    states: List[str]
    events: List[str]
    final_state: str
    home_error: float               # m, true robot position vs true start position at the end
    home_yaw_error: float           # rad
    shield_used: bool
    max_excursion: float            # m, farthest the robot went from home
    first_move_after_launch: Optional[float]
    duration: float


class SimWorld:
    def __init__(self, config=None, brain_obj=None, tracker=None):
        self.c = config or SimConfig()
        self.rng = np.random.default_rng(self.c.seed)
        self.brain = brain_obj or brain.EvaderBrain()
        self.tracker = tracker or tracking.MultiTracker()
        self.robot = motion.RobotSim(self.brain.model, (0.0, 0.0, 0.0))
        self.odom = [0.0, 0.0, 0.0]
        self.pending = []           # (deliver_time, Measurement)
        self.clock = 0.0            # sim time carries over between run() calls (multi-cycle tests)
        self.home_true = self.robot.pose
        self.scan_pts = self.scan_time = None

    # ------------------------------------------------------------------ sensors
    def scan(self, balls, t):
        """360 beams from the true robot pose, returned as points in the robot frame."""
        x, y, yaw = self.robot.pose
        rel = np.arange(360) * (2 * math.pi / 360)
        ang = yaw + rel
        dx, dy = np.cos(ang), np.sin(ang)
        xmin, xmax, ymin, ymax = self.c.room
        with np.errstate(divide="ignore", invalid="ignore"):
            tx = np.where(dx > 1e-9, (xmax - x) / dx, np.where(dx < -1e-9, (xmin - x) / dx, np.inf))
            ty = np.where(dy > 1e-9, (ymax - y) / dy, np.where(dy < -1e-9, (ymin - y) / dy, np.inf))
        r = np.minimum(tx, ty)
        circles = list(self.c.obstacles) + [(b.p[0], b.p[1], b.radius) for b in balls if b.active(t)]
        for cx, cy, cr in circles:
            ox, oy = x - cx, y - cy
            bb = ox * dx + oy * dy
            disc = bb * bb - (ox * ox + oy * oy - cr * cr)
            hit = disc >= 0
            tc = np.where(hit, -bb - np.sqrt(np.where(hit, disc, 0.0)), np.inf)
            r = np.where((tc > 0) & (tc < r), tc, r)
        r = r + self.rng.normal(0.0, self.c.scan_noise, r.size)
        ok = r < self.c.lidar_range
        return np.stack([r[ok] * np.cos(rel[ok]), r[ok] * np.sin(rel[ok])], axis=1)

    def camera_sees(self, ball):
        """Number of cameras that see the ball (each gives its own detection)."""
        x, y, yaw = self.robot.pose
        d = ball.p - np.array([x, y])
        rng = float(np.hypot(*d))
        if rng >= self.c.camera_range:
            return 0
        yaws = self.c.camera_yaws or [self.c.camera_yaw]
        half = math.radians(self.c.camera_hfov_deg) / 2
        return sum(1 for cy in yaws if abs(wrap_angle(math.atan2(d[1], d[0]) - yaw - cy)) < half)

    def camera_measurement(self, ball, t):
        d = ball.p - np.array(self.robot.pose[:2])
        rng = float(np.hypot(*d))
        u = d / rng
        n = np.array([-u[1], u[0]])
        r = (self.c.camera_rel_noise * rng) ** 2 * np.outer(u, u) + self.c.camera_tan_noise ** 2 * np.outer(n, n)
        return tracking.Measurement(t, self.rng.multivariate_normal(ball.p, r), r, tracking.SOURCE_CAMERA)

    def lidar_measurement(self, ball, t):
        r = self.c.lidar_ball_noise ** 2 * np.eye(2)
        return tracking.Measurement(t, self.rng.multivariate_normal(ball.p, r), r, tracking.SOURCE_LIDAR)

    # ------------------------------------------------------------------ odometry
    def odom_step(self, v, w, dt):
        v *= 1.0 + self.c.odom_scale_error
        w *= 1.0 + self.c.odom_yaw_error
        mid = self.odom[2] + 0.5 * w * dt
        self.odom[0] += v * math.cos(mid) * dt
        self.odom[1] += v * math.sin(mid) * dt
        self.odom[2] = wrap_angle(self.odom[2] + w * dt)

    def world_to_odom(self, z):
        """Map a world-frame measurement into the (possibly drifted) odom frame."""
        # odom frame = world frame transformed by (odom_pose ∘ true_pose^-1)
        tx, ty, tyaw = self.robot.pose
        ox, oy, oyaw = self.odom
        dyaw = oyaw - tyaw
        c, s = math.cos(dyaw), math.sin(dyaw)
        rel = np.asarray(z) - np.array([tx, ty])
        return np.array([ox + c * rel[0] - s * rel[1], oy + s * rel[0] + c * rel[1]]), dyaw

    # ------------------------------------------------------------------ main loop
    def run(self, balls, duration, enabled=True, until_home=True):
        """Simulate until the robot is home and idle again (or `duration`). Ball launch times are
        relative to the start of this call; calling run() again continues the same world."""
        c = self.c
        base = self.clock
        for ball in balls:
            ball.launch_time += base
        dt = c.physics_dt
        brain_every = max(1, int(round(1.0 / (c.brain_rate * dt))))
        cam_every = max(1, int(round(1.0 / (c.camera_rate * dt))))
        lidar_every = max(1, int(round(1.0 / (c.lidar_rate * dt))))
        home_true = self.home_true
        scan_pts, scan_time = self.scan_pts, self.scan_time
        states, events = [], []
        min_gap, hit, shield_used, max_exc = math.inf, False, False, 0.0
        first_move = None
        launch = min((b.launch_time for b in balls), default=base)
        out = None
        n_steps = int(round(duration / dt))
        t = 0.0
        k0 = int(round(base / dt))
        t = base
        for k in range(k0, k0 + n_steps):
            t = k * dt
            # --- balls
            for ball in balls:
                if not ball.active(t):
                    continue
                speed = float(np.hypot(*ball.v))
                if ball.decel > 0 and speed > 0:
                    ball.v *= max(speed - ball.decel * dt, 0.0) / speed
                ball.p += ball.v * dt
                xmin, xmax, ymin, ymax = c.room
                if not (xmin + ball.radius < ball.p[0] < xmax - ball.radius and
                        ymin + ball.radius < ball.p[1] < ymax - ball.radius):
                    ball.v[:] = 0.0
                gap = float(np.hypot(*(ball.p - np.array(self.robot.pose[:2])))) - c.contact_radius - ball.radius
                min_gap = min(min_gap, gap)
                hit = hit or gap < 0.0

            # --- sensors -> tracker (with latency)
            if k % cam_every == 0:
                for ball in balls:
                    if ball.active(t):
                        for _ in range(self.camera_sees(ball)):
                            m = self.camera_measurement(ball, t + 1e-4 * _)
                            self.pending.append((t + c.camera_latency, m))
            if k % lidar_every == 0:
                scan_pts, scan_time = self.scan(balls, t), t
                for ball in balls:
                    if c.lidar_ball and ball.active(t) and                             np.hypot(*(ball.p - np.array(self.robot.pose[:2]))) < c.lidar_range:
                        self.pending.append((t + c.lidar_latency, self.lidar_measurement(ball, t)))
            due = [p for p in self.pending if p[0] <= t]
            self.pending = [p for p in self.pending if p[0] > t]
            for _, m in sorted(due, key=lambda p: p[1].t):
                z, dyaw = self.world_to_odom(m.z)
                rot = np.array([[math.cos(dyaw), -math.sin(dyaw)], [math.sin(dyaw), math.cos(dyaw)]])
                self.tracker.add_measurement(tracking.Measurement(m.t, z, rot @ m.r @ rot.T, m.source))

            # --- brain
            if k % brain_every == 0:
                self.tracker.prune(t)
                tracks = []
                for tr in self.tracker.tracks:
                    x, p = tr.state(t)
                    tracks.append(threat.TrackState(tr.id, x, p, t, tr.is_moving(t), tr.confirmed,
                                                    t - tr.created, tr.sources))
                inp = brain.BrainInputs(now=t, pose=tuple(self.odom), vel=(self.robot.v, self.robot.w),
                                        pose_time=t, scan_base=scan_pts, scan_time=scan_time,
                                        tracks=tracks, tracks_time=t, enabled=enabled)
                out = self.brain.step(inp)
                self.robot.command(out.v, out.w)
                events.extend("%.2f %s" % (t, e) for e in out.events)
                if not states or states[-1] != out.state:
                    states.append(out.state)
                shield_used = shield_used or out.shield
                if first_move is None and t >= launch and (abs(out.v) > 1e-3 or abs(out.w) > 1e-3):
                    first_move = t - launch

            # --- robot + odometry
            self.robot.step(dt)
            self.odom_step(self.robot.v, self.robot.w, dt)
            max_exc = max(max_exc, math.hypot(self.robot.x - home_true[0], self.robot.y - home_true[1]))

            if until_home and out is not None and out.state == "IDLE" and t > launch + 1.0 and \
                    len(states) > 1 and states[-2] in ("ALIGNING", "RETURNING") and all(not b.active(t) or np.hypot(*b.v) < 1e-6 or
                                            np.hypot(*(b.p - np.array(self.robot.pose[:2]))) > 2.5
                                            for b in balls):
                break

        self.clock = t + dt
        self.scan_pts, self.scan_time = scan_pts, scan_time
        return SimResult(hit=hit, min_gap=min_gap, states=states, events=events,
                         final_state=out.state if out else "?",
                         home_error=math.hypot(self.robot.x - home_true[0], self.robot.y - home_true[1]),
                         home_yaw_error=abs(wrap_angle(self.robot.yaw - home_true[2])),
                         shield_used=shield_used, max_excursion=max_exc,
                         first_move_after_launch=first_move, duration=t - base)


# --------------------------------------------------------------------------- #
# Ball seeker simulation
# --------------------------------------------------------------------------- #
@dataclass
class SeekerResult:
    found: bool                     # reached ARRIVED at least once
    time_to_arrive: Optional[float]
    final_state: str
    final_distance: float           # m, robot centre to ball centre at the end
    final_bearing: float            # rad, ball direction relative to the robot heading at the end
    min_ball_gap: float             # m, closest robot body to ball surface (negative = bumped it)
    min_wall_gap: float             # m, closest robot body to any wall/obstacle
    states: List[str]
    events: List[str]
    max_from_start: float


class SeekerSim:
    """Robot + front camera (+ LiDAR) + one ball, driven by evader.seeker.BallSeeker."""

    def __init__(self, seeker, config=None, ball_xy=(2.0, 0.0), start_pose=(0.0, 0.0, 0.0), use_scan=True,
                 camera_min_range=0.3, range_bias=1.0, ball_in_scan=True, false_far_rate=0.0, beep_stall=0.0,
                 miss_rate=0.0, ball_removed_at=None):
        """Real-camera troubles (seen on the robot, 2026-12-09) can be switched on:
        camera_min_range: closer than this the camera loses the ball (fills / leaves the frame)
        range_bias:       camera distance off by this factor (uncalibrated camera / mount)
        ball_in_scan:     False = the LiDAR cannot see the ball (ball lower than its scan plane)
        false_far_rate:   chance per frame of a bogus far detection in the ball's direction
        miss_rate:        chance per frame the detector misses the ball (real robot: ~40%)
        ball_removed_at:  s: someone picks the ball up (it vanishes from camera and LiDAR)
        The camera never sees the ball through an obstacle.
        """
        self.camera_min_range, self.range_bias = camera_min_range, range_bias
        self.ball_in_scan, self.false_far_rate = ball_in_scan, false_far_rate
        self.miss_rate, self.ball_removed_at = miss_rate, ball_removed_at
        # beep_stall: s the robot's odometry freezes after each arrival beep (OpenCR plays it blocking)
        self.beep_stall, self.beeps = beep_stall, 0
        self.stall_from = self.stall_until = -1.0
        self.stall_pose = None
        self.world = SimWorld(config or SimConfig(camera_yaws=[0.0], lidar_ball=False))
        self.c = self.world.c
        self.world.robot = motion.RobotSim(seeker.model, start_pose)
        self.robot = self.world.robot
        self.seeker = seeker
        self.ball = SimBall(ball_xy, (0.0, 0.0), 0.0)
        self.use_scan = use_scan
        self.rng = self.world.rng

    def _wall_gap(self):
        x, y = self.robot.x, self.robot.y
        xmin, xmax, ymin, ymax = self.c.room
        gap = min(x - xmin, xmax - x, y - ymin, ymax - y)
        for cx, cy, cr in self.c.obstacles:
            gap = min(gap, math.hypot(x - cx, y - cy) - cr)
        return gap - self.c.contact_radius

    def _occluded(self, rel):
        """Is the line of sight from the robot to the ball blocked by an obstacle?"""
        o = np.array([self.robot.x, self.robot.y])
        L = float(np.hypot(*rel))
        u = rel / L
        for cx, cy, cr in self.c.obstacles:
            d = np.array([cx, cy]) - o
            t = float(np.clip(d @ u, 0.0, L))
            if np.hypot(*(d - t * u)) < cr:
                return True
        return False

    def run(self, duration, enabled=True, ball_velocity_at=None):
        """ball_velocity_at(t) -> (vx, vy) lets the ball move (e.g. pushed away after arrival)."""
        c = self.c
        dt = 1.0 / 60.0
        yaws = c.camera_yaws or [0.0]
        half = math.radians(c.camera_hfov_deg) / 2
        states, events, detections = [], [], []
        scan_pts = None
        found_at = None
        min_ball_gap = min_wall_gap = math.inf
        start = np.array([self.robot.x, self.robot.y])
        max_from_start = 0.0
        out = None
        t = 0.0
        for k in range(int(round(duration / dt))):
            t = k * dt
            if ball_velocity_at is not None:
                self.ball.v = np.array(ball_velocity_at(t), dtype=float)
                self.ball.p += self.ball.v * dt
            gone = self.ball_removed_at is not None and t >= self.ball_removed_at
            if gone:
                self.ball.p = np.array([1e3, 1e3])
            rel = self.ball.p - np.array([self.robot.x, self.robot.y])
            dist = float(np.hypot(*rel))
            min_ball_gap = min(min_ball_gap, dist - c.contact_radius - self.ball.radius)
            min_wall_gap = min(min_wall_gap, self._wall_gap())
            if k % 4 == 0:                                         # camera, 15 fps
                bearing = math.atan2(rel[1], rel[0]) - self.robot.yaw
                seen = any(abs(wrap_angle(bearing - cy)) < half for cy in yaws)
                missed = bool(self.miss_rate) and self.rng.random() < self.miss_rate
                if seen and self.camera_min_range < dist < c.camera_range and not self._occluded(rel) and not missed:
                    u = rel / dist
                    n = np.array([-u[1], u[0]])
                    robot_xy = np.array([self.robot.x, self.robot.y])
                    noisy = robot_xy + rel * self.range_bias + self.rng.normal(0, c.camera_rel_noise * dist) * u + \
                        self.rng.normal(0, c.camera_tan_noise) * n
                    if self.false_far_rate and self.rng.random() < self.false_far_rate:
                        noisy = robot_xy + u * self.rng.uniform(2.5, 5.0)     # same direction, far away
                    r_odom = noisy - np.array([self.robot.x, self.robot.y])
                    cy_, sy_ = math.cos(self.robot.yaw), math.sin(self.robot.yaw)
                    detections.append((cy_ * r_odom[0] + sy_ * r_odom[1], -sy_ * r_odom[0] + cy_ * r_odom[1]))
            if self.use_scan and k % 6 == 0:                       # LiDAR, 10 Hz
                scan_pts = self.world.scan([self.ball] if self.ball_in_scan else [], t)
            if k % 3 == 0:                                         # seeker, 20 Hz
                inp = seeker_inputs(t, (self.robot.x, self.robot.y, self.robot.yaw), (self.robot.v, self.robot.w),
                                    scan_pts if self.use_scan else None, detections, enabled)
                if t < self.stall_until:                           # motor board busy beeping: odom frozen
                    inp.pose, inp.pose_time = self.stall_pose, self.stall_from
                detections = []
                out = self.seeker.step(inp)
                if out.arrived and self.beep_stall > 0:
                    self.beeps += 1
                    self.stall_from, self.stall_until = t, t + self.beep_stall
                    self.stall_pose = inp.pose
                if t >= self.stall_until:                          # commands are ignored while it beeps
                    self.robot.command(out.v, out.w)
                events.extend("%.2f %s" % (t, e) for e in out.events)
                if not states or states[-1] != out.state:
                    states.append(out.state)
                if out.state == "ARRIVED" and found_at is None:
                    found_at = t
            self.robot.step(dt)
            max_from_start = max(max_from_start, float(np.hypot(self.robot.x - start[0], self.robot.y - start[1])))
        rel = self.ball.p - np.array([self.robot.x, self.robot.y])
        return SeekerResult(found=found_at is not None, time_to_arrive=found_at,
                            final_state=out.state if out else "?", final_distance=float(np.hypot(*rel)),
                            final_bearing=wrap_angle(math.atan2(rel[1], rel[0]) - self.robot.yaw),
                            min_ball_gap=min_ball_gap, min_wall_gap=min_wall_gap, states=states,
                            events=events, max_from_start=max_from_start)


def seeker_inputs(t, pose, vel, scan, detections, enabled):
    from evader import seeker as _seeker
    return _seeker.SeekerInputs(now=t, pose=pose, pose_time=t, vel=vel, scan_base=scan,
                                detections=list(detections), enabled=enabled)
