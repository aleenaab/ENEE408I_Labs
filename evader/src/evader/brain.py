"""The evader's decision layer: a state machine around threat assessment, planning and control.

    INIT ──> IDLE ⇄ TRACKING ──threat──> DODGING ──done──> HOLDING ──clear──> RETURNING ──> ALIGNING ──> IDLE
                                  │          │ plan becomes infeasible           ▲ threat        │ threat
                                  └─(no feasible dodge)─> DEFENDING ──done──────┘  └──> DODGING ◀┘
    any state ──stale sensors──> FAULT ──recovered──> IDLE / RETURNING
    any state ──disabled──> DISABLED (still assesses and plans, never moves: a dry run)

EvaderBrain.step() takes one snapshot of the world (BrainInputs) and returns the velocity
command and everything worth publishing (BrainOutput). It has no ROS in it, so the same
code runs in evader_brain.py on the robot and in the simulator/tests on a laptop.
"""
import math
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from evader import icp, motion, planner, threat
from evader.geometry import wrap_angle


@dataclass
class BrainParams:
    trigger_count: int = 2           # consecutive threat cycles before reacting (filters one-off blips)
    min_track_age: float = 0.0       # s a track must exist before it can trigger a dodge
    lidar_only_min_age: float = 0.4  # s a track seen ONLY by the LiDAR must exist first (real LiDARs make
                                     # short-lived phantom tracks on furniture edges; ~4 scans at 9 Hz)
    speed_sigmas: float = 0.0        # require speed > this many sigmas of its own uncertainty (0 = off)
                                     # (simulation: both gates above only made dodging worse; reacting early wins)
    shield_speed_sigmas: float = 3.0 # deploy the shield only if the ball's speed is this confident ...
    shield_contact_margin: float = 0.03  # ... and the best dodge is predicted to pass closer than this (m)
                                     # body-to-body. A plan can miss our safety margins and still clear the ball.
    replan_period: float = 0.2       # s between re-checks of the dodge in progress
    reverse_window: float = 0.08     # m: a dodge may still reverse direction until the robot has moved this far
    commit_tolerance: float = 0.04   # m: keep the current dodge unless its predicted ball clearance drops below -this
    hold_min: float = 1.0            # s to wait at the safe spot before considering a return
    clear_horizon: float = 3.0       # s of ball path checked against the way home
    clear_margin: float = 0.10       # m extra berth between a ball's path and the way home
    home_tolerance: float = 0.03     # m
    home_yaw_tolerance: float = 0.06 # rad
    icp_enabled: bool = True
    icp_settle: float = 0.4          # s stopped before taking the alignment scan
    icp_tolerance: float = 0.03      # m: larger offsets are corrected
    icp_yaw_tolerance: float = 0.05  # rad
    icp_max_attempts: int = 2
    icp_min_inliers: float = 0.6
    icp_max_rms: float = 0.05        # m
    background_reset_drift: float = 0.10  # m of accumulated correction before asking the LiDAR to relearn
    odom_timeout: float = 0.3        # s
    scan_timeout: float = 1.0
    use_scan: bool = True            # LiDAR scan for obstacle checks, safety stop and home re-alignment
    ghost_duration: float = 2.0      # s to keep predicting a threatening ball after it leaves every camera's
                                     # view (e.g. the robot turned away while dodging) ...
    ghost_max: float = 8.0           # ... or longer, up to this, while its predicted path has not yet
                                     # gone past home (a slow ball can take 6 s to arrive)
    tracks_timeout: float = 1.0
    fault_recover: float = 1.0       # s of fresh data before leaving FAULT
    init_settle: float = 1.0         # s of fresh data before capturing home
    stop_distance: float = 0.05      # m between the robot edge and a LiDAR point in the travel direction
    corridor_margin: float = 0.03    # m added to the robot radius for the "way home is blocked" check
                                     # (keep below planner obstacle_margin so a dodge never blocks its own return)
    accel_noise: float = 0.2         # used to predict tracks forward to "now"

    @classmethod
    def from_dict(cls, values):
        known = {}
        for k, v in (values or {}).items():
            if k in cls.__dataclass_fields__:
                known[k] = type(getattr(cls, k))(v)
        return cls(**known)


@dataclass
class BrainInputs:
    now: float
    pose: Optional[tuple] = None             # (x, y, yaw) in odom
    vel: tuple = (0.0, 0.0)                  # (v, w)
    pose_time: Optional[float] = None
    scan_base: Optional[np.ndarray] = None   # N x 2 LiDAR points in base_footprint
    scan_time: Optional[float] = None
    tracks: List[threat.TrackState] = field(default_factory=list)
    tracks_time: Optional[float] = None
    enabled: bool = True


@dataclass
class BrainOutput:
    v: float = 0.0
    w: float = 0.0
    shield: bool = False
    state: str = "INIT"
    threat: Optional[object] = None          # threat.Threat (the field name shadows the module here)
    plan: Optional[object] = None            # planner.Plan
    home: Optional[tuple] = None
    events: List[str] = field(default_factory=list)
    reset_background: bool = False


def _compose(pose, x, y):
    c, s = math.cos(pose[2]), math.sin(pose[2])
    return pose[0] + c * x - s * y, pose[1] + s * x + c * y


class EvaderBrain:
    def __init__(self, params=None, model=None, gains=None, threat_params=None, planner_params=None):
        self.p = params or BrainParams()
        self.model = model or motion.RobotModel()
        self.gains = gains or motion.ControllerGains()
        self.tp = threat_params or threat.ThreatParams(robot_radius=self.model.radius)
        self.planner = planner.EscapePlanner(self.model, self.gains, self.tp, planner_params)

        self.state = "INIT"
        self.state_since = 0.0
        self.home = None                 # (x, y, yaw) in odom
        self.reference_scan = None       # N x 2 in base_footprint, taken at home
        self.executor = None
        self.plan = None
        self.threat_streak = 0
        self.last_replan = -math.inf
        self.fresh_since = None
        self.align_attempts = 0
        self.accumulated_correction = 0.0
        self.resume_state = None
        self.committed = None            # unit vector (odom) of the current dodge's escape direction
        self.episode_start = None        # robot position when the current threat episode began
        self.shield = False              # deflector deployed?
        self.threat_ids = set()          # tracks that have been a threat
        self.moving_ids = set()          # tracks that have been seen moving
        self.ghosts = {}                 # id -> last TrackState of a threat that went out of view
        self.out = BrainOutput()

    # ------------------------------------------------------------------ helpers
    def _set_state(self, state, now, why=""):
        if state != self.state:
            self.out.events.append("%s -> %s%s" % (self.state, state, (": " + why) if why else ""))
            self.state = state
            self.state_since = now

    def _fresh(self, inp):
        p = self.p
        problems = []
        if inp.pose is None or inp.pose_time is None or inp.now - inp.pose_time > p.odom_timeout:
            problems.append("odom")
        if p.use_scan and (inp.scan_base is None or inp.scan_time is None or
                           inp.now - inp.scan_time > p.scan_timeout):
            problems.append("scan")
        if inp.tracks_time is None or inp.now - inp.tracks_time > p.tracks_timeout:
            problems.append("tracks")
        return problems

    def _near_home(self, pose):
        return self.home is not None and math.hypot(pose[0] - self.home[0], pose[1] - self.home[1]) < 0.1

    def _scan_odom(self, inp):
        if inp.scan_base is None or not len(inp.scan_base):
            return None
        c, s = math.cos(inp.pose[2]), math.sin(inp.pose[2])
        pts = inp.scan_base
        return np.stack([inp.pose[0] + c * pts[:, 0] - s * pts[:, 1],
                         inp.pose[1] + s * pts[:, 0] + c * pts[:, 1]], axis=1)

    def _safety(self, v, w, inp):
        """Stop forward/backward motion if something is right in the way (always on)."""
        if abs(v) < 1e-6 or inp.scan_base is None or not len(inp.scan_base):
            return v, w
        pts = inp.scan_base
        r = self.model.radius
        ahead = pts[(np.sign(pts[:, 0]) == np.sign(v)) & (np.abs(pts[:, 1]) < r + 0.02)]
        if len(ahead) and float(np.min(np.abs(ahead[:, 0]))) - r < self.p.stop_distance:
            self.out.events.append("safety stop: obstacle %.2f m %s" %
                                   (float(np.min(np.abs(ahead[:, 0]))), "ahead" if v > 0 else "behind"))
            return 0.0, w
        return v, w

    def _start_plan(self, plan, now, track=None):
        """Run a plan. Infeasible plans mean DEFENDING (shield down) if we trust the ball's speed;
        otherwise it is a best-effort dodge while the speed estimate firms up."""
        self.plan = plan
        self.executor = plan.executor
        self.last_replan = now
        d = plan.poses[-1, :2] - plan.poses[0, :2]
        n = float(np.hypot(*d))
        if n > 0.05 and (self.committed is None or float(d @ self.committed) < 0.5 * n):
            self.committed = d / n          # first plan of the episode, or a deliberate reversal
        state = "DODGING"
        if not plan.feasible:
            confident = track is None or track.speed > self.p.shield_speed_sigmas * track.speed_sigma
            if confident and plan.contact_clearance < self.p.shield_contact_margin:
                state = "DEFENDING"
                self.shield = True
        self._set_state(state, now, "%s (ball clearance %+.2f m%s)" % (
            plan.name, plan.ball_clearance, "" if plan.feasible or state == "DEFENDING" else ", best effort"))

    def _may_reverse(self, inp):
        if self.episode_start is None:
            return True
        return float(np.hypot(*(np.array(inp.pose[:2]) - self.episode_start))) < self.p.reverse_window

    @staticmethod
    def _track(tracks, urgent):
        if urgent is None:
            return None
        return next((t for t in tracks if t.id == urgent.track_id), None)

    def _way_home_clear(self, inp, tracks, scan_odom):
        """(clear?, reason). Balls must not cross the way home; LiDAR must show it empty."""
        pos = inp.pose[:2]
        radius = self.tp.robot_radius + self.tp.ball_radius + self.tp.margin + self.p.clear_margin
        for track in tracks:
            if track.moving and threat.path_comes_near_segment(track, pos, self.home[:2], radius,
                                                               self.p.clear_horizon, self.tp.dt,
                                                               self.tp.friction_decel):
                return False, "ball %d crosses the way home" % track.id
        if scan_odom is not None and len(scan_odom):
            a, b = np.asarray(pos), np.asarray(self.home[:2])
            ab = b - a
            length2 = float(ab @ ab)
            if length2 > 1e-6:
                s = np.clip((scan_odom - a) @ ab / length2, 0.0, 1.0)
                d = np.hypot(*(scan_odom - (a + np.outer(s, ab))).T)
                # ignore points beyond the far end (behind home)
                blocking = (d < self.model.radius + self.p.corridor_margin) & (s > 0.0) & (s < 1.0)
                if blocking.any():
                    return False, "something is in the way home"
        return True, ""

    # ------------------------------------------------------------------ main step
    def step(self, inp: BrainInputs) -> BrainOutput:
        self.out = BrainOutput(state=self.state, home=self.home, plan=self.plan)
        now = inp.now
        problems = self._fresh(inp)

        # ---- sensor health -------------------------------------------------
        if problems:
            self.fresh_since = None
            if self.state == "INIT":
                hints = {"odom": "odom (is turtlebot3_robot.launch running?)",
                         "scan": "LiDAR /scan (turtlebot3_robot.launch, or use_scan:=false)",
                         "tracks": "/evade/tracks (ball_tracker)"}
                self.out.events.append("waiting for " + ", ".join(hints[p] for p in problems))
            if self.state not in ("INIT", "FAULT"):
                self.resume_state = self.state
                self.executor = None
                self._set_state("FAULT", now, "stale " + ", ".join(problems))
            self.out.state = self.state
            return self.out
        if self.fresh_since is None:
            self.fresh_since = now

        tracks = self._with_ghosts([t.at(now, self.p.accel_noise) for t in inp.tracks if t.confirmed], now)
        if not self.p.use_scan:
            inp.scan_base = None
        scan_odom = self._scan_odom(inp)

        if self.state == "INIT":
            if now - self.fresh_since >= self.p.init_settle:
                self.home = tuple(inp.pose)
                self.reference_scan = None if inp.scan_base is None else inp.scan_base.copy()
                self.out.events.append("home captured at (%.2f, %.2f, %.0f deg)" %
                                       (self.home[0], self.home[1], math.degrees(self.home[2])))
                self._set_state("IDLE" if inp.enabled else "DISABLED", now)
            self.out.state, self.out.home = self.state, self.home
            return self.out

        if self.state == "FAULT":
            if now - self.fresh_since < self.p.fault_recover:
                return self.out
            self._set_state("IDLE" if self._near_home(inp.pose) else "RETURNING", now, "sensors back")
            self.executor = None

        # ---- threats ---------------------------------------------------------
        eligible = [t for t in tracks if t.age >= self.p.min_track_age and
                    t.speed > self.p.speed_sigmas * t.speed_sigma and
                    not (t.sources == 2 and t.age < self.p.lidar_only_min_age)]
        threats = [threat.assess(t, inp.pose[:2], self.tp) for t in eligible]
        urgent = threat.most_urgent(threats)
        self.threat_ids |= {t.track_id for t in threats if t.is_threat}
        self.threat_streak = self.threat_streak + 1 if urgent else 0
        triggered = urgent is not None and self.threat_streak >= self.p.trigger_count
        self.out.threat = urgent or (max(threats, key=lambda t: t.speed) if threats else None)

        # ---- disabled: dry run -------------------------------------------------
        if not inp.enabled:
            if self.state != "DISABLED":
                self.executor = None
                self._set_state("DISABLED", now)
            if triggered and now - self.last_replan >= self.p.replan_period:
                best, _ = self.planner.plan(inp.pose, inp.vel, now, tracks, threats, scan_odom, self.home[:2])
                self.plan = best
                self.last_replan = now
                self.out.events.append("[dry run] would %s %s (clearance %+.2f m)" %
                                       ("dodge:" if best.feasible else "DEFEND with", best.name,
                                        best.ball_clearance))
            self.out.state, self.out.plan, self.out.home = self.state, self.plan, self.home
            return self.out
        if self.state == "DISABLED":
            self._set_state("IDLE" if self._near_home(inp.pose) else "RETURNING", now, "enabled")
            self.executor = None

        # ---- states ------------------------------------------------------------
        v = w = 0.0
        state = self.state

        if state in ("IDLE", "TRACKING", "HOLDING", "RETURNING", "ALIGNING") and triggered:
            if state in ("IDLE", "TRACKING", "RETURNING", "ALIGNING"):
                self.committed = None                    # new threat episode: free to pick any direction
                self.episode_start = np.array(inp.pose[:2])
            best, _ = self.planner.plan(inp.pose, inp.vel, now, tracks, threats, scan_odom, self.home[:2],
                                        prefer_vector=self.committed)
            if best.name == "stop":
                # Nothing beats standing still (usually: too late to move). Hold, shield if contact is likely.
                self.plan = best
                if best.contact_clearance < self.p.shield_contact_margin:
                    self.shield = True
                if state != "HOLDING":
                    self.executor = None
                    self._set_state("HOLDING", now, "best move is to stay put")
            else:
                self.out.events.append("THREAT from ball %d: impact in %.2f s, miss distance %.2f m, %.2f m/s"
                                       % (urgent.track_id, urgent.time_to_impact, urgent.miss_distance,
                                          urgent.speed))
                self._start_plan(best, now, self._track(eligible, urgent))
            state = self.state

        if state in ("IDLE", "TRACKING"):
            moving = any(t.moving for t in tracks)
            self._set_state("TRACKING" if moving else "IDLE", now)

        elif state in ("DODGING", "DEFENDING"):
            if now - self.last_replan >= self.p.replan_period and urgent is not None:
                self.last_replan = now
                current = self.planner.check(self.executor, inp.pose, inp.vel, now, tracks, threats,
                                             scan_odom, self.home[:2])
                keep = current.feasible or (current.reason == "ball" and
                                            current.ball_clearance > -self.p.commit_tolerance)
                if not keep:
                    best, _ = self.planner.plan(inp.pose, inp.vel, now, tracks, threats, scan_odom,
                                                self.home[:2], current=self.executor,
                                                prefer_vector=self.committed,
                                                allow_reverse=self._may_reverse(inp))
                    if best.executor is not self.executor:
                        self.out.events.append("replan: %s no longer safe (%s) -> %s" % (
                            self.executor.name, current.reason, best.name))
                    self._start_plan(best, now, self._track(eligible, urgent))
                else:
                    self.plan = current
            v, w, done = self.executor.step(inp.pose, inp.vel, now)
            if done:
                self.executor = None
                self._set_state("HOLDING", now, "reached safe spot")
                v = w = 0.0

        elif state == "HOLDING":
            if now - self.state_since >= self.p.hold_min and urgent is None:
                clear, why = self._way_home_clear(inp, tracks, scan_odom)
                if clear:
                    self.executor = motion.PlanExecutor(
                        [motion.GoTo(self.home[0], self.home[1]), motion.TurnTo(self.home[2])],
                        self.model, self.gains, "return_home")
                    self.shield = False
                    self._set_state("RETURNING", now, "coast is clear")
                else:
                    self.out.events.append("waiting: " + why)

        if self.state == "RETURNING":
            if self.executor is None:
                self.executor = motion.PlanExecutor(
                    [motion.GoTo(self.home[0], self.home[1]), motion.TurnTo(self.home[2])],
                    self.model, self.gains, "return_home")
            clear, why = self._way_home_clear(inp, tracks, scan_odom)
            if not clear and math.hypot(inp.pose[0] - self.home[0], inp.pose[1] - self.home[1]) > 0.05:
                self.out.events.append("return paused: " + why)
                v = w = 0.0
            else:
                v, w, done = self.executor.step(inp.pose, inp.vel, now)
                if done:
                    self.executor = None
                    self.align_attempts = 0
                    self._set_state("ALIGNING" if self.p.icp_enabled else "IDLE", now, "home")
                    v = w = 0.0
            self.shield = False

        elif self.state == "ALIGNING":
            if self.executor is not None:                       # driving a correction
                v, w, done = self.executor.step(inp.pose, inp.vel, now)
                if done:
                    self.executor = None
                    self.state_since = now                      # settle again before re-checking
            elif now - self.state_since >= self.p.icp_settle and abs(inp.vel[0]) < 0.01:
                self._align(inp, now)

        v, w = self._safety(v, w, inp)
        self.out.v, self.out.w, self.out.shield = v, w, self.shield
        self.out.state, self.out.plan, self.out.home = self.state, self.plan, self.home
        return self.out

    def _with_ghosts(self, tracks, now):
        """Add 'ghosts': threatening balls that dropped out of view, predicted forward for a while."""
        seen = {t.id for t in tracks}
        for t in tracks:
            # Once a ball has been seen moving, keep treating it as moving until its estimated speed
            # really drops. When it leaves the cameras' view the tracker's uncertainty grows and its
            # own "moving" test fails, which would make the robot ignore a ball still rolling at it.
            if t.moving:
                self.moving_ids.add(t.id)
            elif t.id in self.moving_ids and t.speed >= self.tp.min_speed:
                t.moving = True
            else:
                self.moving_ids.discard(t.id)
            if t.id in self.threat_ids:
                self.ghosts[t.id] = t
        out = list(tracks)
        for gid, ghost in list(self.ghosts.items()):
            if gid in seen:
                continue
            age = now - ghost.t
            if age > self.p.ghost_duration and (age > self.p.ghost_max or not self._ghost_still_coming(ghost, now)):
                del self.ghosts[gid]
                self.threat_ids.discard(gid)
                self.moving_ids.discard(gid)
                continue
            g = ghost.at(now, self.p.accel_noise)
            g.moving = True
            out.append(g)
        return out

    def _ghost_still_coming(self, ghost, now):
        """Has the unseen ball's predicted path not yet gone past home (closest approach < 1 s ago)?"""
        if self.home is None:
            return False
        g = ghost.at(now, self.p.accel_noise)
        v = g.x[2:]
        speed2 = float(v @ v)
        if speed2 < 1e-6:
            return False
        t_closest = -float((g.x[:2] - np.asarray(self.home[:2])) @ v) / speed2
        return t_closest > -1.0

    def _align(self, inp, now):
        if inp.scan_base is None or self.reference_scan is None:
            self._set_state("IDLE", now, "no LiDAR scan: skipping re-alignment")
            return
        result = icp.align(inp.scan_base, self.reference_scan, iterations=15, max_points=100)
        if result is None or result.inliers < self.p.icp_min_inliers or result.rms > self.p.icp_max_rms:
            self.out.events.append("ICP skipped (%s)" % ("too few points" if result is None else
                                                         "poor match: %.0f%% inliers, rms %.3f m" %
                                                         (100 * result.inliers, result.rms)))
            self._set_state("IDLE", now)
            return
        if (result.offset <= self.p.icp_tolerance and abs(result.dyaw) <= self.p.icp_yaw_tolerance) \
                or self.align_attempts >= self.p.icp_max_attempts:
            self.out.events.append("aligned: %.1f cm, %.1f deg from home" %
                                   (100 * result.offset, math.degrees(result.dyaw)))
            self._set_state("IDLE", now)
            return
        new_home = icp.corrected_home(inp.pose, result)
        shift = math.hypot(new_home[0] - self.home[0], new_home[1] - self.home[1])
        self.accumulated_correction += shift
        self.out.events.append("ICP: robot is %.1f cm / %.1f deg off home; correcting home by %.1f cm" %
                               (100 * result.offset, math.degrees(result.dyaw), 100 * shift))
        self.home = new_home
        self.align_attempts += 1
        self.executor = motion.PlanExecutor([motion.GoTo(new_home[0], new_home[1]), motion.TurnTo(new_home[2])],
                                            self.model, self.gains, "align")
        if self.accumulated_correction > self.p.background_reset_drift:
            self.out.reset_background = True
            self.accumulated_correction = 0.0
            self.out.events.append("odometry drifted; asking the LiDAR detector to relearn the background")
