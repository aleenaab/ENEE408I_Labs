"""Micromouse follows the TurtleBot by REPLAYING ITS MOVES (no ROS).

20 times a second the TurtleBot tells the mouse two numbers from its odometry:

    s  how far it has driven (m) since the run started, plus `gap` (it starts `gap` m ahead)
    h  which way it is facing now (rad), relative to where it faced at the start

The mouse remembers the heading the TurtleBot had at each distance, and does the same moves itself
`gap` metres of travel later: when it has driven d metres it turns to face the way the TurtleBot
faced at d. So it

  - drives when the TurtleBot drives and stops when it stops (it only goes until it has driven
    `gap` m less than the TurtleBot),
  - turns where the TurtleBot turned (a spin in place is replayed as a spin in place, at the same
    spot), so it follows the same track,
  - never reverses: if the TurtleBot backs up, the mouse waits until it has driven forward again.

The TurtleBot keeps the pair together (the "leash"): if the mouse falls behind, the TurtleBot
slows down and then waits for it. It also waits whenever it hasn't heard from the mouse for a
moment (Wi-Fi hiccup); after `telemetry_lost` seconds of silence the run ends.

Start: put the mouse `gap` m straight behind the TurtleBot, facing the same way, then arm.

The mouse has no encoders: its distance and heading come from the wheel speeds it commands
(calibrated, not measured). MouseFollower below is a Python twin of the firmware's controller
(evader/firmware/mouse_follower/follower_core.h) used by the simulation tests: KEEP THEM IN STEP.

UDP protocol (ASCII; TurtleBot port 5005, mouse port 5006):
  TurtleBot -> mouse   reset,<boot>,<session>,<gap>                start a run: zero distance and heading
                       move,<boot>,<session>,<seq>,<s>,<h>,<v>     TurtleBot distance, heading, speed
                       stop,<boot>                                  end the run
  mouse -> TurtleBot   mouse,<boot>,<tseq>,<session>,<ack seq>,<s>,<x>,<y>,<yaw>,<state>   (20 Hz)
                       (s = distance the mouse has driven; x, y, yaw its dead-reckoned pose,
                        mouse at (0, 0) facing +x at the start)
"""
import math
from dataclasses import dataclass, field
from typing import List

# Mouse states reported in telemetry (same numbers as follower_core.h)
IDLE, FOLLOW, HOLD, TOO_CLOSE, NO_LINK, FAULT = range(6)
STATE_NAMES = {IDLE: "idle", FOLLOW: "following", HOLD: "waiting in place", TOO_CLOSE: "too close, waiting",
               NO_LINK: "no packets, stopped", FAULT: "FAULT (fell too far behind)"}


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def start_to_odom(pose, origin, gap):
    """Mouse pose in its start frame (mouse at (0, 0) facing +x, TurtleBot at (gap, 0)) -> TurtleBot
    odom frame, to show the mouse in rviz."""
    sx, sy, syaw = pose
    ox, oy, oyaw = origin
    c, s = math.cos(oyaw), math.sin(oyaw)
    return ox + c * (sx - gap) - s * sy, oy + s * (sx - gap) + c * sy, wrap(syaw + oyaw)


# --------------------------------------------------------------------------- protocol
def format_reset(boot, session, gap):
    return "reset,%d,%d,%.3f" % (boot, session, gap)


def format_stop(boot):
    return "stop,%d" % boot


def format_move(boot, session, seq, s, h, v):
    return "move,%d,%d,%d,%.4f,%.4f,%.3f" % (boot, session, seq, s, h, v)


@dataclass
class Telemetry:
    boot: int
    tseq: int
    session: int
    ack: int
    s: float
    x: float
    y: float
    yaw: float
    state: int


def parse_telemetry(data):
    """mouse,<boot>,<tseq>,<session>,<ack>,<s>,<x>,<y>,<yaw>,<state> -> Telemetry (ValueError if bad)."""
    text = data.decode("ascii") if isinstance(data, (bytes, bytearray)) else data
    f = text.strip().split(",")
    if len(f) != 10 or f[0] != "mouse":
        raise ValueError("not mouse telemetry: %r" % text[:60])
    boot, tseq, session, ack = (int(v) for v in f[1:5])
    s, x, y, yaw = (float(v) for v in f[5:9])
    state = int(f[9])
    if boot <= 0 or min(tseq, session, ack) < 0 or max(boot, tseq, session, ack) > 0xffffffff:
        raise ValueError("bad counters")
    if not all(math.isfinite(v) for v in (s, x, y, yaw)) or max(abs(s), abs(x), abs(y)) > 10000 or abs(yaw) > 3.2:
        raise ValueError("bad pose")
    if state not in STATE_NAMES:
        raise ValueError("bad state")
    return Telemetry(boot, tseq, session, ack, s, x, y, yaw, state)


# --------------------------------------------------------------------------- TurtleBot side
@dataclass
class LinkParams:
    gap: float = 0.45               # m, TurtleBot centre to mouse centre at the start (measure it)
    min_separation: float = 0.25    # m along the track: closer than this the mouse waits (firmware: same)
    lag_ok: float = 0.08            # m the mouse may fall behind before the TurtleBot slows down ...
    lag_stop: float = 0.25          # ... and at this much the TurtleBot waits for it
    max_linear: float = 0.12        # m/s: TurtleBot speed cap in this mode (keep below the mouse's top speed)
    max_angular: float = 1.2        # rad/s
    reverse_margin: float = 0.05    # m beyond min_separation needed before the TurtleBot may back up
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
    """Limit the TurtleBot's command so the mouse can keep up. Returns (v, w, reason or "")."""
    v = max(-p.max_linear, min(p.max_linear, v))
    w = max(-p.max_angular, min(p.max_angular, w))
    why = ""
    if v < 0.0 and separation < p.min_separation + p.reverse_margin:
        v, why = 0.0, "mouse right behind: not backing up"
    if abs(v) > 0.005 and lag > p.lag_ok:          # spinning in place is fine: the mouse replays it later
        scale = max(0.0, (p.lag_stop - lag) / (p.lag_stop - p.lag_ok))
        v, w = v * scale, w * scale                # same curvature, just slower
        why = "waiting for the mouse (%.0f cm behind)" % (100 * lag) if scale == 0.0 else \
            "slowing for the mouse (%.0f cm behind)" % (100 * lag)
    return v, w, why


@dataclass
class LinkOutput:
    v: float = 0.0
    w: float = 0.0
    packets: List[str] = field(default_factory=list)
    status: str = ""
    events: List[str] = field(default_factory=list)
    s: float = math.nan             # m, the TurtleBot's distance (incl. gap)
    h: float = math.nan             # rad, the TurtleBot's heading relative to the start
    lag: float = math.nan           # m the mouse is behind where it should be (its own estimate)
    separation: float = math.nan    # m between them along the track


class FollowLink:
    """TurtleBot side of the pair: arming handshake, move packets, leash. No ROS, no sockets."""

    def __init__(self, params=None, session_source=None):
        self.p = params or LinkParams()
        self._new_session = session_source or (lambda: __import__("secrets").randbelow(0xfffffffe) + 1)
        self.mouse = None                 # last Telemetry
        self.mouse_at = -math.inf
        self.armed = self.arming = False
        self.session = self.seq = 0
        self.boot = 0
        self.origin = self.last_odom = None
        self.s, self.h = 0.0, 0.0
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
        self.origin = self.last_odom = tuple(odom)
        self.s, self.h = self.p.gap, 0.0
        self.armed = self.arming = True
        self.arm_at = now
        self.stop_reason = ""
        return True, "arming: mouse must be %.2f m straight behind the TurtleBot, same heading" % self.p.gap

    def stop(self, reason):
        if self.armed:
            self.pending_events.append("run stopped: " + reason)
        self.armed = self.arming = False
        self.stop_reason = reason

    def _odometry(self, odom):
        """Add the move since the last tick: distance along the heading (backwards counts negative)."""
        x, y, yaw = odom
        lx, ly, lyaw = self.last_odom
        mid = lyaw + 0.5 * wrap(yaw - lyaw)
        dx, dy = x - lx, y - ly
        if math.hypot(dx, dy) > self.p.max_jump:
            return False
        self.s += dx * math.cos(mid) + dy * math.sin(mid)
        self.h = wrap(yaw - self.origin[2])
        self.last_odom = (x, y, yaw)
        return True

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
                out.packets.append(format_reset(self.boot, self.session, p.gap))
                out.status = "ARMING: waiting for the mouse"
                return out

        if heard and self.mouse.session != self.session:
            self.stop("the mouse ended the run (it went 5 s without packets)" if self.mouse.session == 0
                      else "the mouse is in another run")
            return self._stopped(out)
        if heard and self.mouse.state == FAULT:
            self.stop("the mouse fell more than 1 m behind; put it back in formation and re-arm")
            return self._stopped(out)

        if odom_fresh and not self._odometry(odom):
            self.stop("odometry jumped (TurtleBot restarted?)")
            return self._stopped(out)
        self.seq += 1
        out.packets.append(format_move(self.boot, self.session, self.seq, self.s, self.h,
                                       max(0.0, leader_v) if odom_fresh else 0.0))
        out.s, out.h = self.s, self.h
        if self.mouse is not None and self.mouse.session == self.session:
            out.separation = self.s - self.mouse.s
            out.lag = out.separation - p.gap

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
    MIN_SEPARATION = 0.25           # m along the track (same as LinkParams.min_separation)
    MAX_BEHIND = 1.0                # m behind its place -> FAULT
    AT_PLACE, RESUME = 0.02, 0.05   # m: stop within this of its place when the TurtleBot is stopped
    LEADER_MOVING = 0.02            # m/s
    LOOKAHEAD = 0.02                # m: turn this much before the spot where the TurtleBot turned
    SPACING = 0.005                 # m between remembered headings
    PATH_MAX = 256                  # remembered headings (>= 1.3 m of track)
    SPIN_START, SPIN_END = 0.5, 0.1     # rad heading error: spin in place / back to driving
    K_D, K_H = 1.5, 3.0

    def __init__(self, boot, cal=None):
        self.cal = cal or MouseCalibration()
        self.boot = boot
        self.session = self.retired = self.sequence = 0
        self.last_packet = 0
        self.state = IDLE
        self.gap = 0.45                             # m, sent by the TurtleBot when a run starts
        self._zero()

    def _zero(self):
        self.s = self.x = self.y = self.yaw = 0.0
        self.leader_s = self.leader_v = 0.0
        self.path = [(0.0, 0.0)]                    # (TurtleBot distance, its heading there)
        self.have_move = self.fault = self.holding = self.spinning = False
        self.vl = self.vr = 0.0

    def stop(self):
        self.vl = self.vr = 0.0
        self.have_move = self.fault = self.holding = self.spinning = False
        if self.session:
            self.retired = self.session
        self.session = 0
        self.state = IDLE

    def quantise(self, v):
        """Wheel speeds the motors can do reliably: 0, or between the two calibration points."""
        c, a = self.cal, abs(v)
        if a < 0.5 * c.mps_slow:
            return 0.0
        return math.copysign(min(max(a, c.mps_slow), c.mps_fast), v)

    def integrate(self, dt):
        v = 0.5 * (self.vl + self.vr)
        w = (self.vr - self.vl) / self.cal.track
        self.s += v * dt
        if abs(w) < 1e-6:
            self.x += v * math.cos(self.yaw) * dt
            self.y += v * math.sin(self.yaw) * dt
        else:
            self.x += v / w * (math.sin(self.yaw + w * dt) - math.sin(self.yaw))
            self.y -= v / w * (math.cos(self.yaw + w * dt) - math.cos(self.yaw))
        self.yaw = wrap(self.yaw + w * dt)

    def remember(self, s, h):
        """Record that the TurtleBot faced h when it had driven s."""
        path = self.path
        while len(path) > 1 and path[-1][0] > s + 0.001:   # it backed up: forget the stretch it undid
            path.pop()
        if s - path[-1][0] >= self.SPACING:
            if len(path) >= self.PATH_MAX:
                path.pop(0)
            path.append((s, h))
        elif len(path) > 1:
            path[-1] = (path[-1][0], h)                    # same spot (spinning, or < SPACING on)

    def heading_at(self, s):
        """The TurtleBot's heading when it had driven s: the last remembered one at or before s."""
        path = self.path
        while len(path) > 1 and path[1][0] <= self.s:       # forget what the mouse has passed
            path.pop(0)
        h = path[0][1]
        for ps, ph in path:
            if ps > s:
                break
            h = ph
        return h

    def packet(self, text, now):
        f = text.split(",")
        try:
            if f[0] == "stop" and len(f) == 2:
                if int(f[1]) != self.boot:
                    return False
                self.stop()
                return True
            if f[0] == "reset" and len(f) == 4:
                b, s, gap = int(f[1]), int(f[2]), float(f[3])
                if b != self.boot or not s or s == self.retired or not (0.1 <= gap <= 2.0):
                    return False
                if self.session == s:
                    return True                       # a retry must not zero a moving mouse
                if self.session != 0:
                    return False
                self.session, self.sequence, self.gap = s, 0, gap
                self._zero()
                self.last_packet = now
                return True
            if f[0] == "move" and len(f) == 7:
                b, s, q = int(f[1]), int(f[2]), int(f[3])
                ls, lh, lv = (float(v) for v in f[4:7])
            else:
                return False
        except ValueError:
            return False
        if b != self.boot or not self.session or s != self.session or q <= self.sequence:
            return False
        if not all(math.isfinite(v) for v in (ls, lh, lv)) or abs(ls) > 10000 or abs(lh) > math.pi + 0.01 \
                or not (0.0 <= lv < 2.0):
            return False
        self.leader_s, self.leader_v = ls, lv
        self.remember(ls, lh)
        self.sequence, self.last_packet, self.have_move = q, now, True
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
        if not self.have_move:
            self.state = HOLD
            return
        if self.leader_s - self.s < self.MIN_SEPARATION:
            self.state = TOO_CLOSE
            return
        behind = self.leader_s - self.gap - self.s           # how far to drive to reach its place
        if behind > self.MAX_BEHIND:
            self.fault = True
            self.state = FAULT
            return
        err = wrap(self.heading_at(self.s + self.LOOKAHEAD) - self.yaw)
        moving = self.leader_v > self.LEADER_MOVING
        if behind < -self.AT_PLACE or (not moving and behind < self.AT_PLACE):
            self.holding = True                       # at (or past) its place: wait, never reverse
        elif behind > self.RESUME or moving:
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
        if self.spinning:                             # the TurtleBot turned here: turn the same way
            sp = c.mps_slow if err > 0 else -c.mps_slow
            self.vl, self.vr = -sp, sp
            return
        v_max = c.mps_fast
        w_max = 2.0 * v_max / c.track
        v = max(0.0, min(v_max, self.leader_v + self.K_D * behind))
        w = max(-w_max, min(w_max, self.K_H * err))
        vl, vr = v - 0.5 * w * c.track, v + 0.5 * w * c.track
        m = max(abs(vl), abs(vr))
        if m > v_max:
            vl, vr = vl * v_max / m, vr * v_max / m
        self.vl, self.vr = self.quantise(vl), self.quantise(vr)

    def telemetry(self, tseq):
        return "mouse,%d,%d,%d,%d,%.4f,%.4f,%.4f,%.4f,%d" % (self.boot, tseq, self.session, self.sequence,
                                                            self.s, self.x, self.y, self.yaw, self.state)
