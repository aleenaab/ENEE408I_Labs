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
    close_range: float = 0.8          # m: if the camera loses the ball closer than this, finish on its
                                      #    remembered position (the camera can't see it whole up close)
    blind_time: float = 10.0          # s allowed for that blind finish
    resume_time: float = 1.0          # s the ball must stay farther away before it follows again
    arrived_patience: float = 3.0     # s without any sign of the ball before ARRIVED gives up (LiDAR only)
    ball_sector_margin_deg: float = 6.0   # LiDAR returns within the ball's angular size + this are the ball ...
    lidar_ratio_min: float = 0.55     # ... if their distance is within these factors of the camera's estimate
    lidar_ratio_max: float = 1.7      #     (an uncalibrated camera can be off by ~30%)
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
    pose_timeout: float = 0.5         # s: older odometry -> stop and hold our place ...
    odom_lost_time: float = 5.0       # ... and only after this long start over (WAITING)
    arrive_facing_deg: float = 20.0   # the ball must be within this of straight ahead to count as reached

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
    arrived: bool = False                 # True on the step the robot reaches the ball (beep!)
    lidar_sees_ball: bool = False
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
        self.camera_seen = -math.inf     # last camera detection of the tracked ball
        self.lidar_seen = -math.inf      # last time the LiDAR confirmed it
        self.lidar_ever = False          # has the LiDAR ever seen this ball? (it may be too low)
        self.farther_since = None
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
            locked = self.ball is not None and (inp.now - self.ball_seen < p.ball_timeout or
                                                self.state in ("APPROACH", "ARRIVED", "DETOUR"))
            matches = self.ball is not None and np.hypot(*(q - self.ball)) < max(p.confirm_radius * 1.5,
                                                                                 0.35 * np.hypot(x, y))
            if matches:
                self.ball = (1.0 - p.smoothing) * self.ball + p.smoothing * q
            elif locked:
                continue          # stay on the ball we are chasing; ignore other blobs (fragments, specks)
            elif len(near) >= p.confirm_hits:
                self.ball = np.mean(near, axis=0)
                self.lidar_ever = False
                self.out.events.append("ball spotted at %.2f m" % math.hypot(x, y))
            else:
                continue
            self.ball_seen = self.camera_seen = inp.now
            updated = True
        return updated

    def _ball_sector(self, scan, brg, rng):
        """Mask of LiDAR points that belong to the ball: in its direction and roughly at its distance."""
        p = self.p
        ang = np.arctan2(scan[:, 1], scan[:, 0])
        d = np.hypot(scan[:, 0], scan[:, 1])
        half = math.asin(min(1.0, (p.ball_radius + 0.05) / max(rng, p.ball_radius + 0.06))) + \
            math.radians(p.ball_sector_margin_deg)
        in_dir = np.abs(np.arctan2(np.sin(ang - brg), np.cos(ang - brg))) < half
        centre = d + p.ball_radius
        return in_dir & (centre > p.lidar_ratio_min * rng) & (centre < p.lidar_ratio_max * rng + 0.3)

    def _lidar_ball(self, scan, brg, rng):
        """(range, bearing) of the ball from the LiDAR, or None if it does not see it there."""
        if not self.p.lidar_refine or scan is None or not len(scan) or rng > 3.0:
            return None
        sel = self._ball_sector(scan, brg, rng)
        if sel.sum() < 2:
            return None
        pts = scan[sel]
        d = np.hypot(pts[:, 0], pts[:, 1])
        # A ball is narrow: just outside its angular size there is open space (or something farther)
        # on at least one side. A box or wall face continues at the same distance on both sides.
        dmin = float(d.min())
        ang = np.arctan2(scan[:, 1], scan[:, 0])
        dist = np.hypot(scan[:, 0], scan[:, 1])
        off = np.arctan2(np.sin(ang - brg), np.cos(ang - brg))
        half = math.asin(min(1.0, (self.p.ball_radius + 0.05) / max(dmin + self.p.ball_radius, 0.2))) + \
            math.radians(self.p.ball_sector_margin_deg)
        flank = (np.abs(off) > half) & (np.abs(off) < half + math.radians(10)) & (dist < dmin + 0.08)
        if (flank & (off > 0)).any() and (flank & (off < 0)).any():
            return None
        near = pts[d < d.min() + self.p.ball_radius]          # the near face of the ball
        b = math.atan2(near[:, 1].mean(), near[:, 0].mean())
        return float(d.min()) + self.p.ball_radius, b

    def _ahead_points(self, scan, exclude=None, half_width=None):
        """Robot-frame LiDAR points in the corridor straight ahead (optionally minus the ball)."""
        if scan is None or not len(scan):
            return None
        hw = self.p.robot_radius + 0.03 if half_width is None else half_width
        if exclude is not None:
            scan = scan[~self._ball_sector(scan, *exclude)]      # exclude = (bearing, range) of the ball
        return scan[(scan[:, 0] > 0.0) & (np.abs(scan[:, 1]) < hw)]

    def _blocked_ahead(self, scan, exclude=None):
        pts = self._ahead_points(scan, exclude)
        if pts is None or not len(pts):
            return False
        return float(pts[:, 0].min()) - self.p.robot_radius < self.p.obstacle_stop

    def _free_distance(self, scan, rel_angle, exclude=None):
        """Free straight-line distance (robot edge to first obstacle) at rel_angle from the heading."""
        if scan is None or not len(scan):
            return None
        pts = scan if exclude is None else scan[~self._ball_sector(scan, *exclude)]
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
            gap = math.inf if inp.pose_time is None else now - inp.pose_time
            if self.state == "WAITING" or gap > p.odom_lost_time:
                self.out.events.append("waiting for odometry (is turtlebot3_robot.launch running?)")
                if self.state != "WAITING":
                    self._forget_ball()
                self._set("WAITING", now, "no odometry")
            else:
                # A short gap (e.g. ~2.5 s while the motor board plays the arrival beep): stop and
                # keep our place. Resetting here made it "arrive" again and again at stale spots.
                self.out.events.append("odometry paused; holding still")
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
        rng = brg = math.nan
        if self.ball is not None:
            bx, by = self._to_robot(pose, self.ball)
            rng, brg = math.hypot(bx, by), math.atan2(by, bx)
            # The LiDAR measures the ball exactly (when it is tall enough to be in its scan plane):
            # use it for the distance and keep the ball "in sight" when the camera can't see it.
            if (self.state in ("APPROACH", "ARRIVED", "DETOUR") or now - self.camera_seen < p.ball_timeout) \
                    and abs(brg) < math.radians(100):     # the front camera's ball is never behind us
                lb = self._lidar_ball(inp.scan_base, brg, rng)
                if lb is not None:
                    rng, brg = lb
                    self.ball = self._to_odom(pose, rng * math.cos(brg), rng * math.sin(brg))
                    self.ball_seen = self.lidar_seen = now
                    if not self.lidar_ever:
                        self.lidar_ever = True
                        self.out.events.append("LiDAR sees the ball too (%.2f m)" % rng)
            self.out.lidar_sees_ball = now - self.lidar_seen < 0.3
            self.out.ball_range, self.out.ball_bearing = rng, brg
        fresh = self.ball is not None and now - self.ball_seen < p.ball_timeout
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
                    self.farther_since = self.farther_since or now
                    if now - self.farther_since >= p.resume_time:
                        self._set("APPROACH", now, "ball moved away (%.2f m); following" % rng)
                else:
                    self.farther_since = None
                    if abs(brg) > math.radians(12):
                        w = math.copysign(max(min(p.k_turn * abs(brg), 0.6), p.min_turn), brg)
            if self.state == "APPROACH":
                if rng <= p.target_distance + p.arrive_tolerance:
                    w = self._arrive_if_facing(now, rng, brg)
                else:
                    v, w = self._approach_command(rng, brg, inp.scan_base)
                    self._maybe_detour(now, pose, inp.scan_base, rng, brg)

        # ---- ball not in sight ---------------------------------------------------------
        elif self.state == "APPROACH":
            if self.last_range < p.close_range and now - self.ball_seen < p.blind_time:
                # The camera can't see the whole ball this close: finish on its remembered position.
                if rng <= p.target_distance + p.arrive_tolerance:
                    w = self._arrive_if_facing(now, rng, brg)
                else:
                    v, w = self._approach_command(rng, brg, inp.scan_base)
            else:
                self._set("LOST", now, "lost sight of the ball at %.2f m" % self.last_range)
        elif self.state == "ARRIVED":
            # Stay. Without the camera we can only tell the ball has gone if the LiDAR could see it.
            if self.lidar_ever and inp.scan_base is not None and now - self.ball_seen > p.arrived_patience:
                self._set("LOST", now, "the ball is no longer in front of us")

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
                self._forget_ball()                      # a new search starts from scratch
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

    def _forget_ball(self):
        """Drop the remembered ball so a stale position can't be "found" again by the LiDAR."""
        self.ball = None
        self.ball_seen = self.camera_seen = self.lidar_seen = -math.inf
        self.lidar_ever = False
        self.recent = []

    def _arrive_if_facing(self, now, rng, brg):
        """Close enough: arrive if the ball is in front of us, else turn to face it first."""
        p = self.p
        if abs(brg) <= math.radians(p.arrive_facing_deg):
            self._arrive(now, rng)
            return 0.0
        return math.copysign(max(min(p.k_turn * abs(brg), p.approach_w_max), p.min_turn), brg)

    def _arrive(self, now, rng):
        self.farther_since = None
        self.out.arrived = True
        gap = rng - self.p.ball_radius - self.p.robot_radius
        self._set("ARRIVED", now, "REACHED THE BALL: stopped about %.0f cm in front of it" % (100 * max(gap, 0.0)))

    def _maybe_detour(self, now, pose, scan, rng, brg):
        """Stuck behind something that is not the ball for a while: sidestep toward the open side."""
        p = self.p
        ahead = self._ahead_points(scan, exclude=(brg, rng))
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
            free = {sd: self._free_distance(scan, sd * a, exclude=(brg, rng)) for sd in (1.0, -1.0)}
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

    def _approach_command(self, rng, brg, scan):
        p = self.p
        w = max(-p.approach_w_max, min(p.approach_w_max, p.k_turn * brg))
        if abs(brg) > math.radians(p.align_angle_deg):
            return 0.0, math.copysign(max(abs(w), p.min_turn), brg)       # face it first
        frac = (rng - p.target_distance) / p.slow_zone
        v = p.approach_speed * max(p.min_approach_fraction, min(1.0, frac)) * math.cos(brg)
        v = min(v, max(rng - p.target_distance, 0.0) / 0.5)              # never overshoot the target
        if self._blocked_ahead(scan, exclude=(brg, rng)):
            self.out.events.append("something other than the ball is in the way; waiting")
            v = 0.0
        return v, w
