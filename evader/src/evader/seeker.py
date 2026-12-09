"""Ball seeker: find the red ball with the front camera and drive up to it (no ROS).

    SEARCH_SPIN ──ball confirmed──> APPROACH ──close enough──> ARRIVED
        │   ▲                          │  ▲                       │ ball moved away
        │   └──── nothing new ─────┐   │  └───────────────────────┘
     full turn, no ball            │   │ ball lost (far)
        ▼                          │   ▼
    SEARCH_MOVE ──done/blocked─────┘  LOST: turn toward where it was last seen, then search
    APPROACH blocked by something else ──> DETOUR (sidestep toward the open side) ──> APPROACH

Inputs every step (BallSeeker.step): odometry pose, the LiDAR scan (optional, robot frame),
and the camera detections that arrived since the last step (robot frame). Output: velocity
command, state, log events. The ROS wrapper is scripts/ball_seeker.py.

Detections are stored in the odom frame, so the robot can keep turning toward the ball
between camera frames, and a false detection must repeat at the same spot several times
(confirm_hits within confirm_window) before the robot believes it.
"""
import math
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from evader import motion
from evader.geometry import wrap_angle


@dataclass
class SeekerParams:
    target_distance: float = 0.32     # m, ball centre to robot centre when it stops (~12-15 cm gap)
    arrive_tolerance: float = 0.04    # m
    resume_distance: float = 0.15     # m: follow again once the ball is this much farther than the target
    approach_speed: float = 0.18      # m/s, top speed while approaching (robot max ~0.20)
    slow_zone: float = 0.6            # m before the target where it starts slowing down
    min_approach_fraction: float = 0.2  # never crawl slower than this fraction of approach_speed
    k_turn: float = 2.0               # rad/s per rad of bearing error
    approach_w_max: float = 1.2       # rad/s
    align_angle_deg: float = 25.0     # turn in place first if the ball is more off-centre than this
    min_turn: float = 0.3             # rad/s, smallest useful turn rate (wheel deadband)
    confirm_hits: int = 3             # detections at the same spot ...
    confirm_window: float = 0.6       # ... within this many seconds before the ball is believed
    confirm_radius: float = 0.4       # m, "same spot"
    smoothing: float = 0.4            # 0..1 weight of each new detection in the ball estimate
    ball_timeout: float = 0.8         # s without a detection before the ball counts as lost
    close_range: float = 0.7          # m: losing sight of it closer than this means it is right in front
    lost_turn_time: float = 2.5       # s spent turning toward where it was last seen
    search_w: float = 1.0             # rad/s while spinning to look around (slower = sharper images)
    wander_distance: float = 0.8      # m driven between spins
    min_wander: float = 0.3           # m, shortest drive worth making
    area_radius: float = 2.0          # m, stay within this of the start point (0 = no limit)
    obstacle_stop: float = 0.12       # m between the robot's edge and anything ahead before it stops
    wander_clearance: float = 0.35    # m kept free beyond a wander drive's end
    novelty_weight: float = 1.0       # prefer wander spots far from where we already looked around
    detour_trigger: float = 0.35      # m between the robot's edge and a non-ball obstacle ahead that starts a detour
    blocked_time: float = 0.5         # s it must stay in the way first
    detour_distance: float = 0.4      # m sidestepped (at 60, 90 or 120 deg off the ball's direction), then look again
    robot_radius: float = 0.11
    ball_radius: float = 0.11
    lidar_refine: bool = True         # use the LiDAR for the exact final distance to the ball
    pose_timeout: float = 0.5         # s: older odometry -> stop

    @classmethod
    def from_dict(cls, values):
        known = {}
        for k, v in (values or {}).items():
            if k in cls.__dataclass_fields__:
                known[k] = type(getattr(cls, k))(v)
        return cls(**known)


@dataclass
class SeekerInputs:
    now: float
    pose: Optional[tuple] = None          # (x, y, yaw) odom
    pose_time: Optional[float] = None
    vel: tuple = (0.0, 0.0)
    scan_base: Optional[np.ndarray] = None    # N x 2 LiDAR points in the robot frame (or None)
    detections: List[tuple] = field(default_factory=list)   # [(x, y)] ball centres, robot frame
    enabled: bool = True


@dataclass
class SeekerOutput:
    v: float = 0.0
    w: float = 0.0
    state: str = "WAITING"
    ball_range: float = math.nan          # m, robot centre to ball centre
    ball_bearing: float = math.nan        # rad, + = left
    events: List[str] = field(default_factory=list)


class BallSeeker:
    def __init__(self, params=None, model=None, gains=None):
        self.p = params or SeekerParams()
        self.model = model or motion.RobotModel()
        self.gains = gains or motion.ControllerGains()
        self.state = "WAITING"
        self.state_since = 0.0
        self.start_xy = None
        self.ball = None                  # (x, y) odom
        self.ball_seen = -math.inf
        self.last_range = math.inf
        self.last_bearing = 0.0
        self.recent = []                  # [(t, (x, y))] recent detections in odom
        self.spun = 0.0                   # rad turned in the current search spin
        self.last_yaw = None
        self.spin_dir = 1.0
        self.executor = None
        self.last_move_heading = None
        self.nothing_ahead_since = None
        self.blocked_since = None
        self.detour_side = 0.0           # +1 left / -1 right, kept for the whole approach
        self.looked_from = []            # positions where a full search spin was done
        self.out = SeekerOutput()

    # ------------------------------------------------------------------ helpers
    def _set(self, state, now, why=""):
        if state != self.state:
            self.out.events.append("%s -> %s%s" % (self.state, state, (": " + why) if why else ""))
            self.state = state
            self.state_since = now
            if state == "SEARCH_SPIN":
                self.spun = 0.0
            if state not in ("SEARCH_MOVE", "DETOUR"):
                self.executor = None

    @staticmethod
    def _to_odom(pose, x, y):
        c, s = math.cos(pose[2]), math.sin(pose[2])
        return np.array([pose[0] + c * x - s * y, pose[1] + s * x + c * y])

    @staticmethod
    def _to_robot(pose, p):
        dx, dy = p[0] - pose[0], p[1] - pose[1]
        c, s = math.cos(pose[2]), math.sin(pose[2])
        return c * dx + s * dy, -s * dx + c * dy

    def _ingest(self, inp):
        """Add new detections; return True if the ball estimate was confirmed/updated."""
        p = self.p
        updated = False
        for x, y in inp.detections:
            q = self._to_odom(inp.pose, x, y)
            self.recent.append((inp.now, q))
            self.recent = [(t, r) for t, r in self.recent if inp.now - t <= p.confirm_window]
            near = [r for _, r in self.recent if np.hypot(*(r - q)) < p.confirm_radius]
            tracking = (self.ball is not None and inp.now - self.ball_seen < p.ball_timeout
                        and np.hypot(*(q - self.ball)) < p.confirm_radius * 1.5)
            if tracking:
                self.ball = (1.0 - p.smoothing) * self.ball + p.smoothing * q
            elif len(near) >= p.confirm_hits:
                self.ball = np.mean(near, axis=0)
                self.out.events.append("ball spotted at %.2f m" % math.hypot(x, y))
            else:
                continue
            self.ball_seen = inp.now
            updated = True
        return updated

    def _ahead_points(self, scan, exclude=None, half_width=None):
        """Robot-frame LiDAR points in the corridor straight ahead (optionally minus the ball)."""
        if scan is None or not len(scan):
            return None
        hw = self.p.robot_radius + 0.03 if half_width is None else half_width
        pts = scan[(scan[:, 0] > 0.0) & (np.abs(scan[:, 1]) < hw)]
        if exclude is not None and len(pts):
            pts = pts[np.hypot(pts[:, 0] - exclude[0], pts[:, 1] - exclude[1]) > self.p.ball_radius + 0.12]
        return pts

    def _blocked_ahead(self, scan, exclude=None):
        pts = self._ahead_points(scan, exclude)
        if pts is None or not len(pts):
            return False
        return float(pts[:, 0].min()) - self.p.robot_radius < self.p.obstacle_stop

    def _lidar_range(self, scan, bx, by, rng):
        """Ball centre distance from the LiDAR when it sees the ball ahead (more exact up close)."""
        if not self.p.lidar_refine or scan is None or not len(scan) or rng > 1.3:
            return rng
        bearing = math.atan2(by, bx)
        ang = np.arctan2(scan[:, 1], scan[:, 0])
        d = np.hypot(scan[:, 0], scan[:, 1])
        sel = (np.abs(np.arctan2(np.sin(ang - bearing), np.cos(ang - bearing))) < math.radians(12)) & \
              (d < rng + 0.3) & (d > 0.05)
        if not sel.any():
            return rng
        surface = float(d[sel].min())
        centre = surface + self.p.ball_radius
        return centre if abs(centre - rng) < 0.35 else rng

    def _free_distance(self, scan, rel_angle, exclude=None):
        """Free straight-line distance (robot edge to first obstacle) at rel_angle from the heading."""
        if scan is None or not len(scan):
            return None
        pts = scan
        if exclude is not None:
            pts = pts[np.hypot(pts[:, 0] - exclude[0], pts[:, 1] - exclude[1]) > self.p.ball_radius + 0.12]
        c, s = math.cos(-rel_angle), math.sin(-rel_angle)
        rot = np.stack([c * pts[:, 0] - s * pts[:, 1], s * pts[:, 0] + c * pts[:, 1]], axis=1)
        ahead = rot[(rot[:, 0] > 0.0) & (np.abs(rot[:, 1]) < self.p.robot_radius + 0.05)]
        return float(ahead[:, 0].min()) - self.p.robot_radius if len(ahead) else 3.0

    def _choose_wander(self, pose, scan):
        """Heading (odom) and distance for the next search move, or None if boxed in."""
        p = self.p
        best = None
        for k in range(12):
            rel = math.radians(30 * k) - math.pi
            heading = wrap_angle(pose[2] + rel)
            free = self._free_distance(scan, rel)
            if free is None:
                free = p.wander_distance + p.wander_clearance   # no LiDAR: assume open (unsafe!)
            dist = min(p.wander_distance, free - p.wander_clearance)
            if dist < p.min_wander:
                continue
            end = np.array(pose[:2]) + dist * np.array([math.cos(heading), math.sin(heading)])
            score = min(free, 3.0)
            if p.area_radius > 0 and self.start_xy is not None:
                out_now = np.hypot(*(np.array(pose[:2]) - self.start_xy))
                out_end = np.hypot(*(end - self.start_xy))
                if out_end > p.area_radius and out_end >= out_now:
                    continue                                    # would leave the search area
                score -= 0.5 * out_end / p.area_radius          # mild pull toward the middle
            if self.looked_from:                                # go somewhere new
                novelty = min(float(np.hypot(*(end - q))) for q in self.looked_from)
                score += p.novelty_weight * min(novelty, 1.5)
            if self.last_move_heading is not None and \
                    abs(wrap_angle(heading - self.last_move_heading - math.pi)) < math.radians(60):
                score -= 1.0                                    # don't just go back where we came from
            if best is None or score > best[0]:
                best = (score, heading, dist)
        return None if best is None else (best[1], best[2])

    # ------------------------------------------------------------------ main step
    def step(self, inp: SeekerInputs) -> SeekerOutput:
        self.out = SeekerOutput(state=self.state)
        p = self.p
        now = inp.now
        if inp.pose is None or inp.pose_time is None or now - inp.pose_time > p.pose_timeout:
            self.out.events.append("waiting for odometry (is turtlebot3_robot.launch running?)")
            self._set("WAITING", now, "no odometry")
            self.out.state = self.state
            return self.out
        pose = inp.pose
        if self.start_xy is None:
            self.start_xy = np.array(pose[:2])
            self.last_yaw = pose[2]
        if self.state == "WAITING":
            self._set("SEARCH_SPIN", now, "odometry ready")

        # spin bookkeeping
        dyaw = wrap_angle(pose[2] - self.last_yaw) if self.last_yaw is not None else 0.0
        self.last_yaw = pose[2]
        if self.state == "SEARCH_SPIN":
            self.spun += abs(dyaw)

        self._ingest(inp)
        fresh = self.ball is not None and now - self.ball_seen < p.ball_timeout
        rng = brg = math.nan
        if self.ball is not None:
            bx, by = self._to_robot(pose, self.ball)
            rng = math.hypot(bx, by)
            if fresh:
                rng = self._lidar_range(inp.scan_base, bx, by, rng)
            brg = math.atan2(by, bx)
            self.out.ball_range, self.out.ball_bearing = rng, brg
            if fresh:
                self.last_range, self.last_bearing = rng, brg

        if not inp.enabled:
            self.out.state = self.state
            return self.out                                    # v = w = 0, keep watching

        v = w = 0.0
        # ---- ball in sight -------------------------------------------------------------
        if fresh:
            self.nothing_ahead_since = None
            if self.state in ("SEARCH_SPIN", "SEARCH_MOVE", "LOST"):
                self.detour_side = 0.0
                self._set("APPROACH", now, "ball at %.2f m, %+.0f deg" % (rng, math.degrees(brg)))
            if self.state == "ARRIVED":
                if rng > p.target_distance + p.resume_distance:
                    self._set("APPROACH", now, "ball moved away (%.2f m)" % rng)
                elif abs(brg) > math.radians(10):
                    w = math.copysign(max(min(p.k_turn * abs(brg), p.approach_w_max), p.min_turn), brg)
            if self.state == "APPROACH":
                if rng <= p.target_distance + p.arrive_tolerance:
                    self._set("ARRIVED", now, "stopped %.2f m from the ball" % rng)
                else:
                    v, w = self._approach_command(rng, brg, inp.scan_base, bx, by)
                    self._maybe_detour(now, pose, inp.scan_base, rng, brg, bx, by)

        # ---- ball not in sight ---------------------------------------------------------
        elif self.state in ("APPROACH", "ARRIVED"):
            if self.last_range < p.close_range:
                # Too close for the camera to see the whole ball: it is right in front of us.
                if self.state != "ARRIVED":
                    self._set("ARRIVED", now, "ball too close for the camera; stopping")
                ahead = self._ahead_points(inp.scan_base, half_width=0.2)
                if ahead is not None:                          # with LiDAR: is anything still there?
                    gone = not len(ahead) or float(ahead[:, 0].min()) > p.close_range + 0.2
                    if gone:
                        self.nothing_ahead_since = self.nothing_ahead_since or now
                        if now - self.nothing_ahead_since > 1.5:
                            self._set("LOST", now, "ball no longer in front")
                    else:
                        self.nothing_ahead_since = None
            else:
                self._set("LOST", now, "lost sight of the ball at %.2f m" % self.last_range)

        if self.state == "DETOUR":
            v, w, done = self.executor.step(pose, inp.vel, now)
            if v > 0 and self._blocked_ahead(inp.scan_base):
                done = True
            if done:
                v = w = 0.0
                self.blocked_since = None
                if fresh:
                    self._set("APPROACH", now, "around the obstacle")
                else:
                    self._set("LOST", now, "around the obstacle; looking for the ball again")

        if self.state == "LOST" and not fresh:
            if now - self.state_since > p.lost_turn_time:
                self.spin_dir = 1.0 if self.last_bearing >= 0 else -1.0
                self._set("SEARCH_SPIN", now, "searching")
            elif self.ball is not None:
                err = wrap_angle(math.atan2(self.ball[1] - pose[1], self.ball[0] - pose[0]) - pose[2])
                if abs(err) > math.radians(5):
                    w = math.copysign(max(min(p.k_turn * abs(err), p.approach_w_max), p.min_turn), err)

        if self.state == "SEARCH_SPIN" and not fresh:
            if self.spun >= 2.0 * math.pi + math.radians(20):
                self.looked_from.append(np.array(pose[:2]))
                choice = self._choose_wander(pose, inp.scan_base)
                if choice is None:
                    self.out.events.append("boxed in: no open direction; spinning again")
                    self.spun = 0.0
                else:
                    heading, dist = choice
                    self.last_move_heading = heading
                    self.executor = motion.PlanExecutor([motion.TurnTo(heading), motion.Drive(dist)],
                                                        self.model, self.gains, "wander")
                    self._set("SEARCH_MOVE", now, "no ball in sight; moving %.2f m to look elsewhere" % dist)
            else:
                w = self.spin_dir * p.search_w

        if self.state == "SEARCH_MOVE" and not fresh:
            v, w, done = self.executor.step(pose, inp.vel, now)
            if v > 0 and self._blocked_ahead(inp.scan_base):
                self.out.events.append("obstacle ahead; ending this move")
                done = True
            if done:
                v = w = 0.0
                self._set("SEARCH_SPIN", now, "looking around")

        self.out.v, self.out.w, self.out.state = v, w, self.state
        return self.out

    def _maybe_detour(self, now, pose, scan, rng, brg, bx, by):
        """Stuck behind something that is not the ball for a while: sidestep toward the open side."""
        p = self.p
        ahead = self._ahead_points(scan, exclude=(bx, by))
        in_way = (ahead is not None and len(ahead) and abs(brg) <= math.radians(p.align_angle_deg) and
                  float(ahead[:, 0].min()) - p.robot_radius < p.detour_trigger and
                  float(ahead[:, 0].min()) < rng - p.ball_radius)          # nearer than the ball itself
        if not in_way:
            self.blocked_since = None
            return
        self.blocked_since = self.blocked_since or now
        if now - self.blocked_since < p.blocked_time:
            return
        # Sidestep: same side as last time if still possible, else the more open side; wider if needed.
        sides = ([self.detour_side] if self.detour_side else []) + [1.0, -1.0]
        options = []
        for deg in (60.0, 90.0, 120.0):
            a = math.radians(deg)
            free = {sd: self._free_distance(scan, sd * a, exclude=(bx, by)) for sd in (1.0, -1.0)}
            order = sorted(dict.fromkeys(sides), key=lambda sd: (sd != self.detour_side, -free[sd]))
            for sd in order:
                if free[sd] - 0.15 >= 0.2:
                    options.append((sd, a, min(p.detour_distance, free[sd] - 0.15)))
                    break
            if options:
                break
        if options:
            side, a, dist = options[0]
            self.detour_side = side
            plan = [motion.Turn(side * a), motion.Drive(dist)]
            why = "obstacle between us and the ball; going around on the %s" % ("left" if side > 0 else "right")
        else:
            back = self._free_distance(scan, math.pi)
            if back is None or back < 0.3:
                self.out.events.append("boxed in front and behind; waiting")
                return
            plan = [motion.Drive(-0.25)]
            why = "boxed in by the obstacle; backing up to get around it"
        self.executor = motion.PlanExecutor(plan, self.model, self.gains, "detour")
        self._set("DETOUR", now, why)

    def _approach_command(self, rng, brg, scan, bx, by):
        p = self.p
        w = max(-p.approach_w_max, min(p.approach_w_max, p.k_turn * brg))
        if abs(brg) > math.radians(p.align_angle_deg):
            return 0.0, math.copysign(max(abs(w), p.min_turn), brg)       # face it first
        frac = (rng - p.target_distance) / p.slow_zone
        v = p.approach_speed * max(p.min_approach_fraction, min(1.0, frac)) * math.cos(brg)
        v = min(v, max(rng - p.target_distance, 0.0) / 0.5)              # never overshoot the target
        if self._blocked_ahead(scan, exclude=(bx, by)):
            self.out.events.append("something other than the ball is in the way; waiting")
            v = 0.0
        return v, w
