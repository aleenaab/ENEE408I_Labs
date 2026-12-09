"""Ball seeker: find the red ball with the front camera and drive up to it (no ROS).

    SEARCH_SPIN ──ball confirmed──> APPROACH ──camera: ball right in front──> ARRIVED (beep)
        │   ▲                         │   │  ▲                                   │ ball moved away
        │   └──── nothing new ─────┐  │   │  └───────────────────────────────────┘
     full turn, no ball            │  │   └─ camera lost it up close ─> FINAL (last few cm on odometry)
        ▼                          │  │                                    ▼
    SEARCH_MOVE ──done/blocked─────┘  │ lost far away     CHECK: stop and look, back up 20 cm, look again.
                                      ▼                   Camera sees the ball close -> ARRIVED, else LOST
                                    LOST: turn toward where it was, then search
    APPROACH blocked by something else ──> DETOUR (sidestep toward the open side) ──> APPROACH

ONLY THE FRONT CAMERA says where the ball is and whether it was reached. The LiDAR (optional) is
just a bumper: it never moves the ball estimate, and it never ignores anything when deciding whether
the way ahead is clear. (Letting the LiDAR "confirm" the ball made the robot chase and "arrive" at
chair legs and boxes near the ball and then drive into them: robot run, 2026-12-09.)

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
    target_distance: float = 0.38     # m, ball centre to robot centre when it stops (~16 cm gap). Much
                                      #    closer and the 22 cm ball no longer fits in the camera's view
    arrive_tolerance: float = 0.04    # m
    arrive_facing_deg: float = 15.0   # the ball must be within this of straight ahead to count as reached
    arrive_fresh: float = 0.4         # s: "reached" needs a camera detection at most this old
    resume_distance: float = 0.15     # m: follow again once the ball is this much farther than where we stopped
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
    ball_timeout: float = 0.8         # s without a camera detection before the ball counts as out of sight
    resume_time: float = 1.0          # s the ball must stay farther away before it follows again
    blind_range: float = 0.6          # m: the camera lost the ball closer than this, straight ahead ->
    blind_angle_deg: float = 25.0     #    drive the last few cm on odometry (FINAL), then CHECK with the camera
    final_time: float = 4.0           # s, longest FINAL drive
    check_wait: float = 1.0           # s CHECK waits for the camera before backing up
    check_backup: float = 0.2         # m it backs up to get the whole ball back into view
    check_look: float = 1.5           # s it looks after backing up before giving up (LOST)
    check_accept: float = 0.3         # m: in CHECK, a ball this far beyond target_distance counts as reached
    arrived_patience: float = 3.0     # s ARRIVED goes without seeing the ball before it CHECKs it is still there
    bump_arrive_range: float = 0.7    # m: the LiDAR bumper stopped us at something exactly where the camera
                                      #    sees the ball (closer than this) -> that counts as reached too
    ball_sector_margin_deg: float = 8.0  # LiDAR points within the ball's angular size + this ...
    ball_near_factor: float = 0.6     # ... and not nearer than this x the camera's distance may be the ball
                                      #    (only used to tell "ball" from "obstacle in the way", never to move the ball)
    lidar_height: float = 0.18        # m, LiDAR scan plane above the floor (Burger: ~0.18)
    lost_turn_time: float = 2.5       # s spent turning toward where it was last seen
    search_w: float = 1.0             # rad/s while spinning to look around (slower = sharper images)
    wander_distance: float = 0.8      # m driven between spins
    min_wander: float = 0.3           # m, shortest drive worth making
    area_radius: float = 2.0          # m, stay within this of the start point (0 = no limit)
    obstacle_stop: float = 0.12       # m between the robot's edge and ANYTHING ahead before it stops
    brake_gain: float = 1.0           # 1/s: speed limit = this x (free gap ahead - obstacle_stop)
    wander_clearance: float = 0.35    # m kept free beyond a wander drive's end
    novelty_weight: float = 1.0       # prefer wander spots far from where we already looked around
    detour_trigger: float = 0.35      # m between the robot's edge and a non-ball obstacle ahead that starts a detour
    blocked_time: float = 0.5         # s it must stay in the way first
    detour_distance: float = 0.4      # m sidestepped (at 60, 90 or 120 deg off the ball's direction), then look again
    robot_radius: float = 0.11
    ball_radius: float = 0.11
    pose_timeout: float = 0.5         # s: older odometry -> stop and hold our place ...
    odom_lost_time: float = 5.0       # ... and only after this long start over (WAITING)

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
    ball_range: float = math.nan          # m, robot centre to ball centre (camera estimate)
    ball_bearing: float = math.nan        # rad, + = left
    arrived: bool = False                 # True on the step the robot reaches a new ball spot (beep!)
    events: List[str] = field(default_factory=list)


class BallSeeker:
    def __init__(self, params=None, model=None, gains=None):
        self.p = params or SeekerParams()
        self.model = model or motion.RobotModel()
        self.gains = gains or motion.ControllerGains()
        self.state = "WAITING"
        self.state_since = 0.0
        self.start_xy = None
        self.ball = None                  # (x, y) odom, from the camera only
        self.ball_seen = -math.inf        # last camera detection of the tracked ball
        self.last_range = math.inf
        self.last_bearing = 0.0
        self.recent = []                  # [(t, (x, y))] recent detections in odom
        self.spun = 0.0                   # rad turned in the current search spin
        self.last_yaw = None
        self.spin_dir = 1.0
        self.executor = None
        self.last_move_heading = None
        self.blocked_since = None
        self.detour_side = 0.0           # +1 left / -1 right, kept for the whole approach
        self.looked_from = []            # positions where a full search spin was done
        self.farther_since = None
        self.arrived_range = math.nan    # camera distance when we arrived
        self.beeped_at = None            # ball position (odom) of the last announced arrival
        self.check_phase = None          # CHECK: "wait" -> "back" -> "look"
        self.check_since = 0.0
        self.out = SeekerOutput()

    # ------------------------------------------------------------------ helpers
    def _set(self, state, now, why=""):
        if state != self.state:
            self.out.events.append("%s -> %s%s" % (self.state, state, (": " + why) if why else ""))
            self.state = state
            self.state_since = now
            if state == "SEARCH_SPIN":
                self.spun = 0.0
            if state not in ("SEARCH_MOVE", "DETOUR", "CHECK"):
                self.executor = None
            self.blocked_since = None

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
        """Add new camera detections to the ball estimate."""
        p = self.p
        for x, y in inp.detections:
            q = self._to_odom(inp.pose, x, y)
            self.recent.append((inp.now, q))
            self.recent = [(t, r) for t, r in self.recent if inp.now - t <= p.confirm_window]
            near = [r for _, r in self.recent if np.hypot(*(r - q)) < p.confirm_radius]
            locked = self.ball is not None and (inp.now - self.ball_seen < p.ball_timeout or
                                                self.state in ("APPROACH", "ARRIVED", "DETOUR", "FINAL", "CHECK"))
            matches = self.ball is not None and np.hypot(*(q - self.ball)) < max(p.confirm_radius * 1.5,
                                                                                 0.35 * np.hypot(x, y))
            if matches:
                self.ball = (1.0 - p.smoothing) * self.ball + p.smoothing * q
            elif locked and len(near) >= p.confirm_hits and inp.now - self.ball_seen > 0.3:
                # The estimate stopped matching (a bogus detection dragged it off, or the ball moved)
                # while detections keep landing together elsewhere: that is where the ball is.
                self.ball = np.mean(near, axis=0)
            elif locked:
                continue          # stay on the ball we are chasing; ignore other blobs (fragments, specks)
            elif len(near) >= p.confirm_hits:
                self.ball = np.mean(near, axis=0)
                self.out.events.append("ball spotted at %.2f m" % math.hypot(x, y))
            else:
                continue
            self.ball_seen = inp.now

    def _forget_ball(self):
        """Drop the remembered ball: a new search starts from scratch."""
        self.ball = None
        self.ball_seen = -math.inf
        self.recent = []
        self.beeped_at = None

    # ---- LiDAR: a bumper only. It never moves the ball estimate. ----
    def _ahead_points(self, scan, half_width=None):
        """Robot-frame LiDAR points in the corridor straight ahead."""
        if scan is None or not len(scan):
            return None
        hw = self.p.robot_radius + 0.03 if half_width is None else half_width
        return scan[(scan[:, 0] > 0.0) & (np.abs(scan[:, 1]) < hw)]

    def _ahead_gap(self, scan):
        """Free distance from the robot's front edge to the nearest thing ahead (None without LiDAR)."""
        pts = self._ahead_points(scan)
        if pts is None:
            return None
        return float(pts[:, 0].min()) - self.p.robot_radius if len(pts) else 3.0

    def _blocked_ahead(self, scan):
        gap = self._ahead_gap(scan)
        return gap is not None and gap < self.p.obstacle_stop

    def _free_distance(self, scan, rel_angle):
        """Free straight-line distance (robot edge to first obstacle) at rel_angle from the heading."""
        if scan is None or not len(scan):
            return None
        c, s = math.cos(-rel_angle), math.sin(-rel_angle)
        rot = np.stack([c * scan[:, 0] - s * scan[:, 1], s * scan[:, 0] + c * scan[:, 1]], axis=1)
        ahead = rot[(rot[:, 0] > 0.0) & (np.abs(rot[:, 1]) < self.p.robot_radius + 0.05)]
        return float(ahead[:, 0].min()) - self.p.robot_radius if len(ahead) else 3.0

    def _ball_scan_radius(self):
        """Half-width of the ball where the LiDAR's scan plane cuts it (0 if the ball is too low)."""
        dz = self.p.lidar_height - self.p.ball_radius
        return math.sqrt(max(self.p.ball_radius ** 2 - dz * dz, 0.0))

    def _could_be_ball(self, pts, rng, brg):
        """LiDAR points that might be the camera's ball: in its direction and not much nearer."""
        p = self.p
        ang = np.arctan2(pts[:, 1], pts[:, 0])
        d = np.hypot(pts[:, 0], pts[:, 1])
        half = math.asin(min(1.0, (p.ball_radius + 0.05) / max(rng, p.ball_radius + 0.06))) + \
            math.radians(p.ball_sector_margin_deg)
        in_dir = np.abs(np.arctan2(np.sin(ang - brg), np.cos(ang - brg))) < half
        return in_dir & (d + self._ball_scan_radius() > p.ball_near_factor * rng)

    def _bumper_at_ball(self, now, pt, rng, brg):
        """The bumper stopped us at `pt`: is that exactly where the camera sees the ball right now?"""
        p = self.p
        centre = math.hypot(pt[0], pt[1]) + self._ball_scan_radius()
        return (now - self.ball_seen <= p.arrive_fresh and rng <= p.bump_arrive_range and
                abs(brg) <= math.radians(p.arrive_facing_deg) and
                abs(centre - rng) <= max(0.12, 0.35 * rng))   # (uncalibrated camera: ~30% off)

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
            self.out.ball_range, self.out.ball_bearing = rng, brg
        fresh = self.ball is not None and now - self.ball_seen < p.ball_timeout     # camera sees it
        if fresh:
            self.last_range, self.last_bearing = rng, brg

        if not inp.enabled:
            self.out.state = self.state
            return self.out                                    # v = w = 0, keep watching

        scan = inp.scan_base
        v = w = 0.0
        if fresh and self.state in ("SEARCH_SPIN", "SEARCH_MOVE", "LOST", "FINAL"):
            if self.state != "FINAL":
                self.detour_side = 0.0
            self._set("APPROACH", now, "ball at %.2f m, %+.0f deg" % (rng, math.degrees(brg)))

        # ---- APPROACH: drive at the ball the camera sees --------------------------------
        if self.state == "APPROACH":
            if fresh:
                if rng <= p.target_distance + p.arrive_tolerance:
                    w = self._arrive_if_facing(now, rng, brg)
                else:
                    v, w = self._approach_command(rng, brg, scan)
                    self._watch_the_way(now, scan, rng, brg)
            elif self.last_range <= p.blind_range and abs(self.last_bearing) <= math.radians(p.blind_angle_deg):
                self._set("FINAL", now, "camera lost the ball up close (%.2f m); driving the last %.0f cm"
                          % (self.last_range, 100 * max(self.last_range - p.target_distance, 0.0)))
            else:
                self._set("LOST", now, "lost sight of the ball at %.2f m" % self.last_range)

        # ---- FINAL: the last few cm to where the camera last saw it, then confirm ---------
        if self.state == "FINAL":
            if rng <= p.target_distance + p.arrive_tolerance or now - self.state_since > p.final_time or \
                    self._blocked_ahead(scan):
                self._start_check(now, "at the ball's last position; checking with the camera")
            else:
                v, w = self._approach_command(rng, brg, scan)

        # ---- ARRIVED: hold; follow if it moves; check if the camera stops seeing it -------
        if self.state == "ARRIVED":
            if fresh:
                if rng > self.arrived_range + p.resume_distance:
                    self.farther_since = self.farther_since or now
                    if now - self.farther_since >= p.resume_time:
                        self._set("APPROACH", now, "ball moved away (%.2f m); following" % rng)
                else:
                    self.farther_since = None
                    if abs(brg) > math.radians(12):
                        w = math.copysign(max(min(p.k_turn * abs(brg), 0.6), p.min_turn), brg)
            elif now - self.ball_seen > p.arrived_patience:
                self._start_check(now, "camera can't see the ball; checking it is still there")

        if self.state == "CHECK":
            v, w = self._check(now, pose, inp.vel, scan, fresh, rng, brg)

        if self.state == "DETOUR":
            v, w, done = self.executor.step(pose, inp.vel, now)
            if v > 0 and self._blocked_ahead(scan):
                done = True
            if done:
                v = w = 0.0
                if fresh:
                    self._set("APPROACH", now, "around the obstacle")
                else:
                    self._set("LOST", now, "around the obstacle; looking for the ball again")

        if self.state == "LOST" and not fresh:
            if now - self.state_since > p.lost_turn_time:
                self.spin_dir = 1.0 if self.last_bearing >= 0 else -1.0
                self._forget_ball()
                self._set("SEARCH_SPIN", now, "searching")
            elif self.ball is not None:
                err = wrap_angle(math.atan2(self.ball[1] - pose[1], self.ball[0] - pose[0]) - pose[2])
                if abs(err) > math.radians(5):
                    w = math.copysign(max(min(p.k_turn * abs(err), p.approach_w_max), p.min_turn), err)

        if self.state == "SEARCH_SPIN" and not fresh:
            if self.spun >= 2.0 * math.pi + math.radians(20):
                self.looked_from.append(np.array(pose[:2]))
                choice = self._choose_wander(pose, scan)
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
            if v > 0 and self._blocked_ahead(scan):
                self.out.events.append("obstacle ahead; ending this move")
                done = True
            if done:
                v = w = 0.0
                self._set("SEARCH_SPIN", now, "looking around")

        if v > 0.0:                                   # the bumper: never drive into anything the LiDAR sees
            gap = self._ahead_gap(scan)
            if gap is not None:
                v = min(v, max(0.0, p.brake_gain * (gap - p.obstacle_stop)))
        self.out.v, self.out.w, self.out.state = v, w, self.state
        return self.out

    # ------------------------------------------------------------------ arriving
    def _arrive_if_facing(self, now, rng, brg):
        """Close enough: arrive if the camera saw the ball in front of us just now, else turn to face it."""
        p = self.p
        if abs(brg) <= math.radians(p.arrive_facing_deg) and now - self.ball_seen <= p.arrive_fresh:
            self._arrive(now, rng)
            return 0.0
        if abs(brg) <= math.radians(p.arrive_facing_deg):
            return 0.0                                  # wait for the next camera frame
        return math.copysign(max(min(p.k_turn * abs(brg), p.approach_w_max), p.min_turn), brg)

    def _arrive(self, now, rng, how="stopped"):
        self.farther_since = None
        self.arrived_range = rng
        gap = 100 * max(rng - self.p.ball_radius - self.p.robot_radius, 0.0)
        if self.beeped_at is None or np.hypot(*(self.ball - self.beeped_at)) > 0.3:
            self.out.arrived = True                     # a new arrival: announce it (beep)
            self.beeped_at = np.array(self.ball)
            self._set("ARRIVED", now, "REACHED THE BALL: %s about %.0f cm in front of it" % (how, gap))
        else:
            self._set("ARRIVED", now, "still at the ball (about %.0f cm in front of it)" % gap)

    def _start_check(self, now, why):
        self.check_phase, self.check_since = "wait", now
        self._set("CHECK", now, why)

    def _check(self, now, pose, vel, scan, fresh, rng, brg):
        """Stop and look; if the camera still sees nothing, back up a little (the ball may be too
        close to fit in the view) and look again. Arrive only if the camera sees the ball close."""
        p = self.p
        if fresh:
            if rng <= p.target_distance + p.check_accept and abs(brg) <= math.radians(p.blind_angle_deg) \
                    and now - self.ball_seen <= p.arrive_fresh:
                self._arrive(now, rng)
            elif rng > p.target_distance + p.check_accept:
                self._set("APPROACH", now, "ball at %.2f m; going closer" % rng)
            else:
                return 0.0, math.copysign(max(min(p.k_turn * abs(brg), p.approach_w_max), p.min_turn), brg)
            return 0.0, 0.0
        if self.check_phase == "wait" and now - self.check_since > p.check_wait:
            back = self._free_distance(scan, math.pi)
            if back is not None and back < p.check_backup + 0.1:
                self.check_phase, self.check_since = "look", now     # no room behind: just look
            else:
                self.executor = motion.PlanExecutor([motion.Drive(-p.check_backup)], self.model, self.gains,
                                                    "check")
                self.check_phase, self.check_since = "back", now
                self.out.events.append("backing up %.0f cm to see the whole ball" % (100 * p.check_backup))
        if self.check_phase == "back":
            v, w, done = self.executor.step(pose, vel, now)
            if done or now - self.check_since > 3.0:
                self.check_phase, self.check_since = "look", now
                return 0.0, 0.0
            return v, w
        if self.check_phase == "look" and now - self.check_since > p.check_look:
            self._set("LOST", now, "the camera can't find the ball here")
        return 0.0, 0.0

    # ------------------------------------------------------------------ approaching
    def _watch_the_way(self, now, scan, rng, brg):
        """Something ahead: an obstacle to go around, or (bumper stopped us) the ball itself?"""
        p = self.p
        ahead = self._ahead_points(scan)
        if ahead is None or not len(ahead) or abs(brg) > math.radians(p.align_angle_deg):
            self.blocked_since = None
            return
        gap = ahead[:, 0] - p.robot_radius
        other_close = (~self._could_be_ball(ahead, rng, brg)) & (gap < p.detour_trigger)
        blocked = float(gap.min()) < p.obstacle_stop
        if not other_close.any() and not blocked:
            self.blocked_since = None
            return
        self.blocked_since = self.blocked_since or now
        if now - self.blocked_since < p.blocked_time:
            return
        if not other_close.any() and self._bumper_at_ball(now, ahead[int(np.argmin(gap))], rng, brg):
            self._arrive(now, rng, "the bumper stopped it")
            return
        self._start_detour(now, scan, rng, brg)

    def _start_detour(self, now, scan, rng, brg):
        """Sidestep toward the open side: same side as last time if still possible; wider if needed."""
        p = self.p
        sides = ([self.detour_side] if self.detour_side else []) + [1.0, -1.0]
        options = []
        for deg in (60.0, 90.0, 120.0):
            a = math.radians(deg)
            free = {sd: self._free_distance(scan, sd * a) for sd in (1.0, -1.0)}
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
        if self._blocked_ahead(scan):
            self.out.events.append("something close ahead; stopped")
            v = 0.0
        return v, w
