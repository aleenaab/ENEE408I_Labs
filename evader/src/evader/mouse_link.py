"""Micromouse follows the TurtleBot (no ROS).

The TurtleBot tells the mouse, 20 times a second over UDP, where the TurtleBot is and where the
mouse's SLOT is: the point `gap` metres back along the path the TurtleBot has driven. The mouse
drives to its slot and waits there, so it

  - moves when the TurtleBot moves and stops when it stops (the slot only moves when it moves),
  - follows the TurtleBot's path around corners instead of cutting across,
  - never reverses: if the TurtleBot spins in place or backs up, the slot stays where it is.

The TurtleBot keeps the pair together: if the mouse falls behind its slot, the TurtleBot slows down
and then waits for it (the "leash"). It also waits whenever it hasn't heard from the mouse for a
moment (Wi-Fi hiccup); after `telemetry_lost` seconds of silence the run ends.

Shared frame ("mouse_start"), set when the run is armed: the mouse at (0, 0) facing +x, the
TurtleBot `gap` metres straight ahead of it, facing the same way. Put them like that before arming.

The mouse has no encoders: its position is dead-reckoned from the wheel speeds it commands
(calibrated, not measured). MouseFollower below is a Python twin of the firmware's controller
(evader/firmware/mouse_follower/follower_core.h) used by the simulation tests: KEEP THEM IN STEP.

UDP protocol (ASCII; TurtleBot port 5005, mouse port 5006):
  TurtleBot -> mouse   reset,<boot>,<session>                         start a run: zero the pose
                       target,<boot>,<session>,<seq>,<lx>,<ly>,<lyaw>,<lv>,<sx>,<sy>,<cx>,<cy>
                                       leader pose + speed, slot, and the "carrot": the point a little
                                       further along the path that the mouse steers toward
                       stop,<boot>                                     end the run
  mouse -> TurtleBot   mouse,<boot>,<tseq>,<session>,<ack seq>,<x>,<y>,<yaw>,<state>   (20 Hz)
"""
import math
from collections import deque
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

# Mouse states reported in telemetry (same numbers as follower_core.h)
IDLE, FOLLOW, HOLD, TOO_CLOSE, NO_LINK, FAULT = range(6)
STATE_NAMES = {IDLE: "idle", FOLLOW: "following", HOLD: "at its slot", TOO_CLOSE: "too close, waiting",
               NO_LINK: "no packets, stopped", FAULT: "FAULT (lost its slot)"}


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


# --------------------------------------------------------------------------- frames
def to_shared(pose, origin, gap):
    """TurtleBot odom pose -> shared frame. At arming: mouse (0, 0, 0), TurtleBot (gap, 0, 0)."""
    x, y, yaw = pose
    ox, oy, oyaw = origin
    dx, dy = x - ox, y - oy
    c, s = math.cos(oyaw), math.sin(oyaw)
    return gap + c * dx + s * dy, -s * dx + c * dy, wrap(yaw - oyaw)


def shared_to_odom(pose, origin, gap):
    """Shared frame pose (x, y, yaw) -> TurtleBot odom frame (to show the mouse in rviz)."""
    sx, sy, syaw = pose
    ox, oy, oyaw = origin
    c, s = math.cos(oyaw), math.sin(oyaw)
    return ox + c * (sx - gap) - s * sy, oy + s * (sx - gap) + c * sy, wrap(syaw + oyaw)


# --------------------------------------------------------------------------- trail
class Trail:
    """Breadcrumbs of the TurtleBot's path; the mouse's slot is `gap` metres back along it.

    Only forward driving lays breadcrumbs. Spinning in place or backing up leaves the slot where
    it is, so the mouse never has to reverse or swing around."""

    def __init__(self, gap, spacing=0.01):
        if not (math.isfinite(gap) and gap > 0):
            raise ValueError("gap must be positive")
        self.gap, self.spacing = gap, spacing
        self.points = deque([(0.0, 0.0, 0.0), (gap, 0.0, gap)])     # (x, y, path length so far)

    @property
    def length(self):
        return self.points[-1][2]

    def update(self, x, y, yaw):
        lx, ly, s = self.points[-1]
        dx, dy = x - lx, y - ly
        d = math.hypot(dx, dy)
        if d >= self.spacing and dx * math.cos(yaw) + dy * math.sin(yaw) > 0.5 * d:   # driving forward
            self.points.append((x, y, s + d))
        return self.slot()

    def slot(self):
        target = self.length - self.gap
        while len(self.points) > 2 and self.points[1][2] <= target:
            self.points.popleft()
        return self.at(target)

    def at(self, s):
        """Point on the path at path length s (clamped to the stored stretch)."""
        pts = self.points
        for (ax, ay, sa), (bx, by, sb) in zip(pts, list(pts)[1:]):
            if s <= sb or (bx, by, sb) == pts[-1]:
                f = max(0.0, min(1.0, (s - sa) / (sb - sa))) if sb > sa else 1.0
                return ax + f * (bx - ax), ay + f * (by - ay)
        return pts[-1][0], pts[-1][1]

    def carrot(self, lookahead):
        """The point `lookahead` m further along the path than the slot (the mouse steers at it)."""
        return self.at(self.length - self.gap + lookahead)


# --------------------------------------------------------------------------- protocol
def format_reset(boot, session):
    return "reset,%d,%d" % (boot, session)


def format_stop(boot):
    return "stop,%d" % boot


def format_target(boot, session, seq, leader, leader_v, slot, carrot):
    return "target,%d,%d,%d,%.4f,%.4f,%.4f,%.3f,%.4f,%.4f,%.4f,%.4f" % (
        boot, session, seq, leader[0], leader[1], leader[2], leader_v, slot[0], slot[1], carrot[0], carrot[1])


@dataclass
class Telemetry:
    boot: int
    tseq: int
    session: int
    ack: int
    x: float
    y: float
    yaw: float
    state: int


def parse_telemetry(data):
    """mouse,<boot>,<tseq>,<session>,<ack>,<x>,<y>,<yaw>,<state> -> Telemetry (ValueError if bad)."""
    text = data.decode("ascii") if isinstance(data, (bytes, bytearray)) else data
    f = text.strip().split(",")
    if len(f) != 9 or f[0] != "mouse":
        raise ValueError("not mouse telemetry: %r" % text[:60])
    boot, tseq, session, ack = (int(v) for v in f[1:5])
    x, y, yaw = (float(v) for v in f[5:8])
    state = int(f[8])
    if boot <= 0 or min(tseq, session, ack) < 0 or max(boot, tseq, session, ack) > 0xffffffff:
        raise ValueError("bad counters")
    if not all(math.isfinite(v) for v in (x, y, yaw)) or max(abs(x), abs(y)) > 1000 or abs(yaw) > 3.2:
        raise ValueError("bad pose")
    if state not in STATE_NAMES:
        raise ValueError("bad state")
    return Telemetry(boot, tseq, session, ack, x, y, yaw, state)


# --------------------------------------------------------------------------- TurtleBot side
@dataclass
class LinkParams:
    gap: float = 0.45               # m, TurtleBot centre to mouse centre along the path (measure at the start)
    lookahead: float = 0.12         # m along the path past the slot that the mouse steers toward
    min_separation: float = 0.28    # m: closer than this the mouse waits (same value in the firmware)
    lag_ok: float = 0.08            # m the mouse may trail its slot before the TurtleBot slows down ...
    lag_stop: float = 0.25          # ... and at this lag the TurtleBot waits for it
    max_linear: float = 0.12        # m/s: TurtleBot speed cap in this mode (keep below the mouse's top speed)
    max_angular: float = 1.2        # rad/s
    reverse_margin: float = 0.10    # m beyond min_separation needed before the TurtleBot may back up
    odom_timeout: float = 0.5       # s
    cmd_timeout: float = 0.5        # s without a command from the seeker -> stop
    telemetry_hold: float = 0.5     # s without word from the mouse -> TurtleBot waits
    telemetry_lost: float = 5.0     # s without word from the mouse -> the run ends
    reset_timeout: float = 3.0      # s for the mouse to acknowledge the start of a run
    max_jump: float = 0.3           # m: a bigger odometry jump between ticks ends the run
    drive_unarmed: bool = False     # let the TurtleBot drive while no run is armed

    @classmethod
    def from_dict(cls, values):
        known = {k: type(getattr(cls, k))(v) for k, v in (values or {}).items() if k in cls.__dataclass_fields__}
        return cls(**known)


def leash(v, w, lag, separation, p):
    """Limit the TurtleBot's command so the mouse can keep its place. Returns (v, w, reason or "")."""
    v = max(-p.max_linear, min(p.max_linear, v))
    w = max(-p.max_angular, min(p.max_angular, w))
    why = ""
    if v < 0.0 and separation < p.min_separation + p.reverse_margin:
        v, why = 0.0, "mouse right behind: not backing up"
    if abs(v) > 0.005 and lag > p.lag_ok:          # spinning in place doesn't move the slot: never held
        scale = max(0.0, (p.lag_stop - lag) / (p.lag_stop - p.lag_ok))
        v, w = v * scale, w * scale                # same curvature, just slower
        why = "waiting for the mouse (%.0f cm behind its spot)" % (100 * lag) if scale == 0.0 else \
            "slowing for the mouse (%.0f cm behind its spot)" % (100 * lag)
    return v, w, why


@dataclass
class LinkOutput:
    v: float = 0.0
    w: float = 0.0
    packets: List[str] = field(default_factory=list)
    status: str = ""
    events: List[str] = field(default_factory=list)
    leader: Optional[Tuple[float, float, float]] = None     # shared frame
    slot: Optional[Tuple[float, float]] = None
    lag: float = math.nan                                    # m, mouse to its slot (its own estimate)
    separation: float = math.nan                             # m, mouse to TurtleBot centre (estimate)


class FollowLink:
    """TurtleBot side of the pair: arming handshake, trail, target packets, leash. No ROS, no sockets."""

    def __init__(self, params=None, session_source=None):
        self.p = params or LinkParams()
        self._new_session = session_source or (lambda: __import__("secrets").randbelow(0xfffffffe) + 1)
        self.mouse = None                 # last Telemetry
        self.mouse_at = -math.inf
        self.armed = self.arming = False
        self.session = self.seq = 0
        self.boot = 0
        self.origin = self.trail = self.leader = None
        self.arm_at = -math.inf
        self.stop_reason = ""
        self.pending_events = []

    # ---- inputs
    def on_telemetry(self, t, now):
        if self.mouse is not None and t.boot == self.mouse.boot and t.tseq <= self.mouse.tseq:
            return                                                  # old or duplicate packet
        if self.armed and t.boot != self.boot:
            self.stop("the mouse restarted; put both robots back in formation and re-arm")
        if self.mouse is None or t.boot != self.mouse.boot:
            self.pending_events.append("mouse connected (boot id %d)" % t.boot)
        self.mouse, self.mouse_at = t, now

    def arm(self, now, odom):
        """Start a run. Both robots must be in formation: mouse `gap` m straight behind, same heading."""
        if self.armed:
            return False, "already armed"
        if self.mouse is None or now - self.mouse_at > self.p.telemetry_hold:
            return False, "no telemetry from the mouse (is it on, CALIBRATED=true, same hotspot?)"
        if odom is None:
            return False, "no odometry (is turtlebot3_robot.launch running?)"
        self.boot, self.session, self.seq = self.mouse.boot, self._new_session(), 0
        self.origin = tuple(odom)
        self.trail = Trail(self.p.gap)
        self.leader = (self.p.gap, 0.0, 0.0)
        self.armed = self.arming = True
        self.arm_at = now
        self.stop_reason = ""
        return True, "arming: mouse must be %.2f m straight behind the TurtleBot, same heading" % self.p.gap

    def stop(self, reason):
        if self.armed:
            self.pending_events.append("run stopped: " + reason)
        self.armed = self.arming = False
        self.stop_reason = reason

    # ---- every tick (20 Hz)
    def tick(self, now, odom, odom_at, leader_v, cmd, cmd_at):
        p = self.p
        out = LinkOutput()
        out.events, self.pending_events = self.pending_events, []
        heard = self.mouse is not None and now - self.mouse_at <= p.telemetry_hold
        cmd_fresh = cmd is not None and now - cmd_at <= p.cmd_timeout
        odom_fresh = odom is not None and now - odom_at <= p.odom_timeout

        if not self.armed:
            if self.mouse is not None and self.mouse.session != 0:
                out.packets.append(format_stop(self.mouse.boot))       # make sure the mouse is idle
            if p.drive_unarmed and cmd_fresh:
                out.v, out.w, _ = leash(cmd[0], cmd[1], 0.0, math.inf, p)
            out.status = ("STOPPED: %s" % self.stop_reason) if self.stop_reason else \
                ("READY: mouse connected, waiting to arm" if heard else "NO MOUSE: no telemetry yet")
            return out

        if now - self.mouse_at > p.telemetry_lost:
            self.stop("no word from the mouse for %.0f s" % p.telemetry_lost)
            return self._stopped(out)

        if self.arming:
            if heard and self.mouse.session == self.session:
                self.arming = False
                out.events.append("mouse acknowledged the start; following")
            elif now - self.arm_at > p.reset_timeout:
                self.stop("the mouse did not acknowledge the start (firmware matches? right IP?)")
                return self._stopped(out)
            else:
                out.packets.append(format_reset(self.boot, self.session))
                out.status = "ARMING: waiting for the mouse"
                return out

        if heard and self.mouse.session != self.session:
            self.stop("the mouse ended the run (it went %.0f s without packets)" % 5.0 if self.mouse.session == 0
                      else "the mouse is in another run")
            return self._stopped(out)
        if heard and self.mouse.state == FAULT:
            self.stop("the mouse lost its slot (more than 1 m off); put it back in formation and re-arm")
            return self._stopped(out)

        if odom_fresh:
            leader = to_shared(odom, self.origin, p.gap)
            if math.hypot(leader[0] - self.leader[0], leader[1] - self.leader[1]) > p.max_jump:
                self.stop("odometry jumped (TurtleBot restarted?)")
                return self._stopped(out)
            self.leader = leader
            self.trail.update(*leader)
        slot = self.trail.slot()
        self.seq += 1
        out.packets.append(format_target(self.boot, self.session, self.seq, self.leader,
                                         max(0.0, leader_v) if odom_fresh else 0.0, slot,
                                         self.trail.carrot(p.lookahead)))
        out.leader, out.slot = self.leader, slot
        if self.mouse is not None and self.mouse.session == self.session:
            out.lag = math.hypot(slot[0] - self.mouse.x, slot[1] - self.mouse.y)
            out.separation = math.hypot(self.leader[0] - self.mouse.x, self.leader[1] - self.mouse.y)

        if not odom_fresh:
            out.status = "WAITING: no odometry"
        elif not heard:
            out.status = "WAITING: no word from the mouse"
        elif not cmd_fresh:
            out.status = "FOLLOWING: no commands from the seeker"
        else:
            v, w, why = leash(cmd[0], cmd[1], out.lag, out.separation, p)
            out.v, out.w = v, w
            out.status = ("WAITING: " + why) if why.startswith("waiting") else \
                ("FOLLOWING" + ((": " + why) if why else "") + "; mouse " + STATE_NAMES[self.mouse.state])
        return out

    def _stopped(self, out):
        out.v = out.w = 0.0
        if self.mouse is not None:
            out.packets.append(format_stop(self.mouse.boot))
        out.events, self.pending_events = out.events + self.pending_events, []
        out.status = "STOPPED: " + self.stop_reason
        return out


# --------------------------------------------------------------------------- mouse (firmware twin)
@dataclass
class MouseCalibration:
    """Measured on the floor in the firmware's calibration mode (see the .ino)."""
    pwm_slow: int = 100
    mps_slow: float = 0.10          # m/s straight at pwm_slow
    pwm_fast: int = 160
    mps_fast: float = 0.20          # m/s straight at pwm_fast
    spin_deg_per_s: float = 360.0   # spinning in place at pwm_fast

    @property
    def track(self):                # effective wheel spacing (m)
        return 2.0 * self.mps_fast / math.radians(self.spin_deg_per_s)

    def pwm(self, wheel_speed):
        """Wheel speed (m/s, one of the quantised values) -> signed PWM."""
        if wheel_speed == 0.0:
            return 0
        slope = (self.mps_fast - self.mps_slow) / (self.pwm_fast - self.pwm_slow)
        duty = self.pwm_slow + (abs(wheel_speed) - self.mps_slow) / slope
        duty = int(round(max(self.pwm_slow, min(255, duty))))
        return duty if wheel_speed > 0 else -duty


class MouseFollower:
    """Python twin of tail::Follower in follower_core.h. Times in ms (uint32 in C++)."""
    LINK_HOLD_MS, LINK_LOST_MS = 300, 5000
    MIN_SEPARATION = 0.28
    MAX_ERROR = 1.0
    AT_SLOT, RESUME, OVERSHOOT = 0.04, 0.07, 0.15
    LEADER_MOVING = 0.02
    SPIN_START, SPIN_END = 0.6, 0.15
    K_D, K_H = 1.5, 3.0

    def __init__(self, boot, cal=None):
        self.cal = cal or MouseCalibration()
        self.boot = boot
        self.session = self.retired = self.sequence = 0
        self.last_packet = 0
        self.x = self.y = self.yaw = 0.0
        self.leader = (0.0, 0.0, 0.0)
        self.leader_v = 0.0
        self.slot = self.carrot = (0.0, 0.0)
        self.have_target = self.fault = self.holding = self.spinning = False
        self.vl = self.vr = 0.0
        self.state = IDLE

    def stop(self):
        self.vl = self.vr = 0.0
        self.have_target = self.fault = self.holding = self.spinning = False
        if self.session:
            self.retired = self.session
        self.session = 0

    def quantise(self, v):
        """Wheel speeds the motors can do reliably: 0, or between the two calibration points."""
        c, a = self.cal, abs(v)
        if a < 0.5 * c.mps_slow:
            return 0.0
        return math.copysign(min(max(a, c.mps_slow), c.mps_fast), v)

    def integrate(self, dt):
        v = 0.5 * (self.vl + self.vr)
        w = (self.vr - self.vl) / self.cal.track
        if abs(w) < 1e-6:
            self.x += v * math.cos(self.yaw) * dt
            self.y += v * math.sin(self.yaw) * dt
        else:
            self.x += v / w * (math.sin(self.yaw + w * dt) - math.sin(self.yaw))
            self.y -= v / w * (math.cos(self.yaw + w * dt) - math.cos(self.yaw))
        self.yaw = wrap(self.yaw + w * dt)

    def packet(self, text, now):
        f = text.split(",")
        try:
            if f[0] == "stop" and len(f) == 2:
                if int(f[1]) != self.boot:
                    return False
                self.stop()
                return True
            if f[0] == "reset" and len(f) == 3:
                b, s = int(f[1]), int(f[2])
                if b != self.boot or not s or s == self.retired:
                    return False
                if self.session == s:
                    return True                       # a retry must not zero a moving mouse
                if self.session != 0:
                    return False
                self.session, self.sequence = s, 0
                self.x = self.y = self.yaw = 0.0
                self.vl = self.vr = 0.0
                self.have_target = self.fault = self.holding = self.spinning = False
                self.last_packet = now
                return True
            if f[0] == "target" and len(f) == 12:
                b, s, q = int(f[1]), int(f[2]), int(f[3])
                lx, ly, lyaw, lv, sx, sy, cx, cy = (float(v) for v in f[4:12])
            else:
                return False
        except ValueError:
            return False
        if b != self.boot or not self.session or s != self.session or q <= self.sequence:
            return False
        vals = (lx, ly, lyaw, lv, sx, sy, cx, cy)
        if not all(math.isfinite(v) for v in vals) or max(abs(lx), abs(ly), abs(sx), abs(sy), abs(cx), abs(cy)) > 1000 \
                or abs(lyaw) > math.pi + 0.01 or not (0.0 <= lv < 2.0):
            return False
        self.leader, self.leader_v, self.slot, self.carrot = (lx, ly, lyaw), lv, (sx, sy), (cx, cy)
        self.sequence, self.last_packet, self.have_target = q, now, True
        return True

    def control(self, now, connected):
        c = self.cal
        self.vl = self.vr = 0.0
        if not self.session:
            self.state = IDLE
            return
        if self.fault:
            self.state = FAULT
            return
        age = (now - self.last_packet) & 0xffffffff
        if not connected or age > self.LINK_HOLD_MS:
            self.state = NO_LINK
            if age > self.LINK_LOST_MS:
                self.stop()                           # the run is over; the TurtleBot must re-arm
            return
        if not self.have_target:
            self.state = HOLD
            return
        if math.hypot(self.leader[0] - self.x, self.leader[1] - self.y) < self.MIN_SEPARATION:
            self.state = TOO_CLOSE
            return
        dx, dy = self.slot[0] - self.x, self.slot[1] - self.y
        d = math.hypot(dx, dy)
        if d > self.MAX_ERROR:
            self.fault = True
            self.state = FAULT
            return
        ahead = dx * math.cos(self.yaw) + dy * math.sin(self.yaw)       # slot distance along our heading
        cx, cy = self.carrot[0] - self.x, self.carrot[1] - self.y
        err = wrap(math.atan2(cy, cx) - self.yaw) if math.hypot(cx, cy) > 0.02 else 0.0
        moving = self.leader_v > self.LEADER_MOVING
        behind = ahead < -self.AT_SLOT and d < self.OVERSHOOT          # slot behind us: never reverse, wait
        if behind or (not moving and d < self.AT_SLOT):                 # at the slot and the TurtleBot stopped
            self.holding = True
        elif d > self.RESUME or (moving and ahead > 0.0):
            self.holding = False
        if self.holding:
            self.spinning = False
            self.state = HOLD
            return
        self.state = FOLLOW
        if abs(err) > self.SPIN_START:
            self.spinning = True
        elif abs(err) < self.SPIN_END:
            self.spinning = False
        if self.spinning:
            s = c.mps_slow if err > 0 else -c.mps_slow
            self.vl, self.vr = -s, s
            return
        v_max = c.mps_fast
        w_max = 2.0 * v_max / c.track
        v = max(0.0, min(v_max, self.leader_v + self.K_D * ahead))
        w = max(-w_max, min(w_max, self.K_H * err))
        vl, vr = v - 0.5 * w * c.track, v + 0.5 * w * c.track
        m = max(abs(vl), abs(vr))
        if m > v_max:
            vl, vr = vl * v_max / m, vr * v_max / m
        self.vl, self.vr = self.quantise(vl), self.quantise(vr)

    def telemetry(self, tseq):
        return "mouse,%d,%d,%d,%d,%.4f,%.4f,%.4f,%d" % (self.boot, tseq, self.session, self.sequence,
                                                       self.x, self.y, self.yaw, self.state)
