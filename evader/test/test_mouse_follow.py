#!/usr/bin/env python3
"""Micromouse-follows-TurtleBot tests (no ROS, no hardware).

Closed loop: the TurtleBot side (evader.mouse_link.FollowLink: its moves -> packets, leash), a Wi-Fi
link with latency, random packet loss and outages, and the mouse (MouseFollower, the Python twin of
the firmware's follower_core.h), which replays the TurtleBot's moves. The "true" mouse can slip, so its own position estimate drifts as on
the real robot.

Run:  python3 evader/test/test_mouse_follow.py      (~10 s)
"""
import math
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from evader import motion  # noqa: E402
from evader.mouse_link import (FAULT, HOLD, IDLE, TOO_CLOSE, FollowLink, LinkParams,  # noqa: E402
                               MouseCalibration, MouseFollower, Telemetry, format_move, leash,
                               parse_telemetry)

GAP = 0.45


class PairSim:
    """World frame = the shared frame: mouse starts at (0, 0), TurtleBot at (GAP, 0), both facing +x."""

    def __init__(self, seed=0, latency=0.03, drop=0.0, outages=(), slip=(1.0, 1.0), cal=None, params=None):
        self.rnd = random.Random(seed)
        self.latency, self.drop, self.outages = latency, drop, list(outages)
        self.slip = slip
        self.leader = motion.RobotSim(motion.RobotModel(), (GAP, 0.0, 0.0))
        self.link = FollowLink(params or LinkParams(gap=GAP), session_source=lambda: 4242)
        self.mouse = MouseFollower(boot=777, cal=cal or MouseCalibration())
        self.true = [0.0, 0.0, 0.0]                 # where the mouse really is
        self.to_mouse, self.to_pi = [], []          # (deliver_at, text)
        self.log = []                               # (t, leader xy, true mouse xy, leader v, mouse true speed)

    def _send(self, queue, t, text):
        if any(a <= t < b for a, b in self.outages) or self.rnd.random() < self.drop:
            return
        queue.append((t + self.latency * (0.5 + self.rnd.random()), text))

    def _true_step(self, dt):
        vl, vr = self.mouse.vl * self.slip[0], self.mouse.vr * self.slip[1]
        v, w = 0.5 * (vl + vr), (vr - vl) / self.mouse.cal.track
        x, y, th = self.true
        self.true = [x + v * math.cos(th) * dt, y + v * math.sin(th) * dt, th + w * dt]
        return abs(v)

    def run(self, duration, driver, arm_at=0.2):
        dt = 0.005
        tseq = 0
        cmd = (0.0, 0.0)
        out = None
        for k in range(int(round(duration / dt))):
            t = k * dt
            ms = int(t * 1000)
            # deliveries
            for queue, handler in ((self.to_mouse, lambda s: self.mouse.packet(s, ms)),
                                   (self.to_pi, lambda s: self.link.on_telemetry(parse_telemetry(s), t))):
                ready = [m for m in queue if m[0] <= t]
                for m in ready:
                    queue.remove(m)
                    handler(m[1])
            # mouse firmware loop (200 Hz)
            self.mouse.integrate(dt)
            self.mouse.control(ms, True)
            speed = self._true_step(dt)
            if k % 10 == 0:                                     # telemetry, 20 Hz
                tseq += 1
                self._send(self.to_pi, t, self.mouse.telemetry(tseq))
            # TurtleBot (20 Hz)
            if k % 10 == 5:
                if arm_at is not None and t >= arm_at and not self.link.armed and not self.link.stop_reason:
                    self.link.arm(t, self.leader.pose)
                pose = self.leader.pose
                cmd = driver(t, pose)
                out = self.link.tick(t, pose, t, self.leader.v, cmd, t)
                for pkt in out.packets:
                    self._send(self.to_mouse, t, pkt)
                self.leader.command(out.v, out.w)
                self.log.append((t, (pose[0], pose[1]), (self.true[0], self.true[1]), self.leader.v, speed,
                                 out.status, self.mouse.state))
            self.leader.step(dt)
        return out

    def separations(self, t0=0.0, t1=math.inf):
        return [math.hypot(l[0] - m[0], l[1] - m[1]) for t, l, m, *_ in self.log if t0 <= t < t1]

    def mouse_moved(self, t0, t1):
        pts = [m for t, l, m, *_ in self.log if t0 <= t < t1]
        return math.hypot(pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1])

    def leader_moved(self, t0, t1):
        pts = [l for t, l, m, *_ in self.log if t0 <= t < t1]
        return math.hypot(pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1])


def schedule(*segments):
    """driver from [(until_t, v, w), ...]; (0, 0) after the last one."""
    def driver(t, _pose):
        for until, v, w in segments:
            if t < until:
                return v, w
        return 0.0, 0.0
    return driver


class FollowingTests(unittest.TestCase):
    def test_straight_stop_and_go(self):
        s = PairSim()
        s.run(20.0, schedule((1.0, 0.0, 0.0), (9.0, 0.10, 0.0), (14.0, 0.0, 0.0), (18.0, 0.10, 0.0)))
        moving = s.separations(4.0, 9.0)
        self.assertLess(max(abs(d - GAP) for d in moving), 0.08)          # keeps its distance while moving
        self.assertLess(s.mouse_moved(11.0, 14.0), 0.01)                  # stops when the TurtleBot stops
        self.assertLess(max(abs(d - GAP) for d in s.separations(11.0, 14.0)), 0.06)
        self.assertGreater(s.mouse_moved(14.0, 15.5), 0.05)               # and goes again when it goes
        self.assertGreater(min(s.separations()), 0.30)

    def test_follows_the_path_around_a_corner(self):
        s = PairSim()
        s.run(30.0, schedule((1.0, 0, 0), (9.0, 0.12, 0.0), (10.6, 0.0, 1.0), (19.0, 0.12, 0.0)))
        lead = [(0.01 * k, 0.0) for k in range(46)] + [l for t, l, m, *_ in s.log]   # incl. mouse start -> TurtleBot start
        worst = max(min(math.hypot(m[0] - p[0], m[1] - p[1]) for p in lead) for t, l, m, *_ in s.log if t > 3)
        self.assertLess(worst, 0.10)                                      # on the TurtleBot's track, no corner cut
        self.assertGreater(min(s.separations()), 0.25)
        self.assertLess(s.mouse_moved(26.0, 30.0), 0.01)

    def test_smooth_arc(self):
        s = PairSim()
        s.run(20.0, schedule((1.0, 0, 0), (16.0, 0.10, 0.3)))
        self.assertLess(max(abs(d - GAP) for d in s.separations(5.0, 16.0)), 0.12)   # chord < path on a curve

    def test_spinning_in_place_does_not_move_the_mouse(self):
        s = PairSim()
        s.run(14.0, schedule((1.0, 0, 0), (4.0, 0.10, 0.0), (10.0, 0.0, 1.2)))
        self.assertLess(s.mouse_moved(6.0, 14.0), 0.02)

    def test_backing_up_never_makes_the_mouse_reverse_or_collide(self):
        s = PairSim()
        s.run(16.0, schedule((1.0, 0, 0), (6.0, 0.10, 0.0), (8.0, 0.0, 0.0), (12.0, -0.10, 0.0)))
        self.assertGreater(min(s.separations()), 0.25)
        xs = [m[0] for t, l, m, *_ in s.log if t > 8.0]
        self.assertGreaterEqual(min(xs), xs[0] - 0.01)                    # no reversing

    def test_turtlebot_waits_for_a_slow_mouse(self):
        slow = MouseCalibration(mps_slow=0.05, mps_fast=0.08)              # mouse slower than the TurtleBot
        s = PairSim(cal=slow)
        s.run(20.0, schedule((1.0, 0, 0), (20.0, 0.12, 0.0)))
        self.assertLess(max(s.separations()), GAP + 0.28)
        self.assertTrue(any("WAITING" in e[5] or "slowing" in e[5] for e in s.log))

    def test_wheel_slip_and_lossy_wifi(self):
        # The mouse has no encoders: a left/right speed mismatch turns it without it knowing. With the
        # wheels trimmed to within ~1% (firmware calibration step) and 20% of packets lost it still keeps
        # its place; both wheels 10% slow just makes it lag a little. (Untrimmed, 7% off: >1 m off.)
        for slip in ((0.99, 1.0), (1.0, 0.99), (0.9, 0.9)):
            for seed in range(3):
                s = PairSim(seed=seed, drop=0.2, slip=slip)
                s.run(20.0, schedule((1.0, 0, 0), (10.0, 0.10, 0.0), (12.0, 0.0, 0.0), (18.0, 0.10, 0.2)))
                self.assertTrue(s.link.armed, s.log[-1][5])
                self.assertGreater(min(s.separations()), 0.30, slip)
                self.assertLess(max(s.separations()), GAP + 0.15, slip)


class WifiTests(unittest.TestCase):
    def test_short_outage_pauses_both_and_resumes(self):
        s = PairSim(outages=[(6.0, 7.5)])
        s.run(14.0, schedule((1.0, 0, 0), (14.0, 0.10, 0.0)))
        self.assertTrue(s.link.armed)
        self.assertLess(s.leader_moved(6.7, 7.5), 0.01)                  # TurtleBot waited
        self.assertLess(s.mouse_moved(6.5, 7.5), 0.01)                   # mouse stopped (no packets)
        self.assertGreater(s.leader_moved(9.0, 11.0), 0.15)              # both going again
        self.assertGreater(s.mouse_moved(9.0, 11.0), 0.15)
        self.assertGreater(min(s.separations()), 0.30)

    def test_long_outage_ends_the_run_safely(self):
        s = PairSim(outages=[(5.0, 12.0)])
        out = s.run(14.0, schedule((1.0, 0, 0), (14.0, 0.10, 0.0)))
        self.assertFalse(s.link.armed)
        self.assertIn("STOPPED", out.status)
        self.assertEqual(s.mouse.state, IDLE)
        self.assertLess(s.leader_moved(6.0, 14.0), 0.01)
        self.assertLess(s.mouse_moved(6.0, 14.0), 0.01)

    def test_turtlebot_does_not_move_before_the_run_is_armed(self):
        s = PairSim()
        s.run(3.0, schedule((3.0, 0.1, 0.0)), arm_at=None)
        self.assertLess(s.leader_moved(0.0, 3.0), 0.001)


class UnitTests(unittest.TestCase):
    @staticmethod
    def started(gap=0.45):
        m = MouseFollower(boot=5)
        m.packet("reset,5,9,%.2f" % gap, 0)
        return m

    def test_mouse_remembers_where_the_turtlebot_turned(self):
        m = self.started()
        q = 0
        for k in range(101):                                              # 0.45 -> 1.45 m facing 0
            q += 1
            m.packet(format_move(5, 9, q, 0.45 + 0.01 * k, 0.0, 0.1), q)
        for k in range(1, 11):                                            # spin in place to 1.5 rad
            q += 1
            m.packet(format_move(5, 9, q, 1.45, 0.15 * k, 0.0), q)
        for k in range(1, 31):                                            # then drive on
            q += 1
            m.packet(format_move(5, 9, q, 1.45 + 0.01 * k, 1.5, 0.1), q)
        self.assertEqual(m.heading_at(1.40), 0.0)
        self.assertAlmostEqual(m.heading_at(1.46), 1.5)                   # turns at the same spot
        m.s = 1.0                                                         # it forgets what it has passed
        self.assertAlmostEqual(m.heading_at(1.0), 0.0)
        self.assertLess(len(m.path), 100)

    def test_backing_up_undoes_the_remembered_track(self):
        m = self.started()
        for k, (s, h) in enumerate([(0.50, 0.0), (0.60, 0.0), (0.70, 0.5), (0.62, 0.5), (0.65, 0.0)], 1):
            m.packet(format_move(5, 9, k, s, h, 0.0), k)
        self.assertEqual([round(p[0], 2) for p in m.path], [0.0, 0.5, 0.6, 0.62, 0.65])   # 0.70 forgotten
        self.assertAlmostEqual(m.heading_at(0.66), 0.0)

    def test_leash(self):
        p = LinkParams()
        self.assertEqual(leash(0.1, 0.5, 0.0, 0.45, p)[:2], (0.1, 0.5))
        v, w, why = leash(0.1, 0.5, 0.3, 0.75, p)
        self.assertEqual((v, w), (0.0, 0.0))
        self.assertIn("waiting", why)
        self.assertEqual(leash(0.0, 1.0, 0.3, 0.75, p)[:2], (0.0, 1.0))  # spinning in place is fine
        self.assertEqual(leash(-0.1, 0.0, 0.0, 0.28, p)[0], 0.0)          # no backing into the mouse
        self.assertAlmostEqual(leash(0.5, 0.0, 0.0, 0.45, p)[0], p.max_linear)

    def test_protocol_round_trip_and_rejections(self):
        m = MouseFollower(boot=5)
        self.assertFalse(m.packet("reset,5,9,5.0", 0))                   # silly gap
        self.assertTrue(m.packet("reset,5,9,0.45", 0))
        self.assertTrue(m.packet(format_move(5, 9, 1, 0.45, 0.0, 0.1), 10))
        self.assertFalse(m.packet(format_move(5, 9, 1, 0.46, 0.0, 0.1), 20))   # old seq
        self.assertFalse(m.packet(format_move(6, 9, 2, 0.46, 0.0, 0.1), 20))   # wrong boot
        self.assertFalse(m.packet("move,5,9,3,nan,0,0", 20))
        self.assertFalse(m.packet("move,5,9,3,0.5,7.0,0", 20))           # heading out of range
        m.s = 0.2
        self.assertTrue(m.packet("reset,5,9,0.45", 30))                  # a retry must not zero the mouse
        self.assertEqual(m.s, 0.2)
        t = parse_telemetry(m.telemetry(3))
        self.assertEqual((t.boot, t.session, t.ack, t.s), (5, 9, 1, 0.2))
        self.assertTrue(m.packet("stop,5", 40))
        self.assertFalse(m.packet("reset,5,9,0.45", 50))                 # a finished run can't be restarted
        for bad in ("mouse,1,2,3", "mouse,0,1,0,0,0,0,0,0,0", "mouse,1,1,0,0,0,0,0,0,9", "hello"):
            with self.assertRaises(ValueError):
                parse_telemetry(bad)

    def test_mouse_faults_when_far_behind(self):
        m = self.started()
        m.packet(format_move(5, 9, 1, 2.0, 0.0, 0.0), 0)
        m.control(5, True)
        self.assertEqual(m.state, FAULT)
        self.assertEqual((m.vl, m.vr), (0.0, 0.0))

    def test_mouse_waits_in_place_and_when_too_close(self):
        m = self.started()
        m.packet(format_move(5, 9, 1, 0.46, 0.0, 0.0), 0)                # TurtleBot stopped 1 cm on
        m.control(5, True)
        self.assertEqual(m.state, HOLD)
        m.packet(format_move(5, 9, 2, 0.20, 0.0, 0.0), 10)               # it backed right up to the mouse
        m.control(15, True)
        self.assertEqual(m.state, TOO_CLOSE)
        self.assertEqual((m.vl, m.vr), (0.0, 0.0))

    def test_link_rejects_stale_telemetry(self):
        link = FollowLink(session_source=lambda: 1)
        link.on_telemetry(Telemetry(5, 10, 0, 0, 0.0, 0.0, 0.0, 0.0, IDLE), 1.0)
        link.on_telemetry(Telemetry(5, 9, 0, 0, 1.0, 1.0, 0.0, 0.0, IDLE), 1.1)
        self.assertEqual(link.mouse.tseq, 10)

    def test_link_measures_moves_from_odometry(self):
        link = FollowLink(LinkParams(gap=0.45), session_source=lambda: 1)
        link.on_telemetry(Telemetry(5, 1, 0, 0, 0.0, 0.0, 0.0, 0.0, IDLE), 0.0)
        link.arm(0.0, (2.0, 1.0, math.pi / 2))                           # odom frame: facing +y
        link.on_telemetry(Telemetry(5, 2, 1, 0, 0.0, 0.0, 0.0, 0.0, HOLD), 0.05)
        link.tick(0.05, (2.0, 1.0, math.pi / 2), 0.05, 0.0, (0.0, 0.0), 0.05)
        out = link.tick(0.10, (2.0, 1.1, math.pi / 2 + 0.2), 0.10, 0.1, (0.0, 0.0), 0.10)
        self.assertAlmostEqual(out.s, 0.55, delta=0.002)                 # gap + 10 cm forward
        self.assertAlmostEqual(out.h, 0.2)
        self.assertTrue(out.packets[0].startswith("move,5,1,2,0.5"), out.packets)
        out = link.tick(0.15, (2.0, 1.05, math.pi / 2 + 0.2), 0.15, -0.1, (0.0, 0.0), 0.15)
        self.assertAlmostEqual(out.s, 0.50, delta=0.003)                 # backing up counts negative


if __name__ == "__main__":
    unittest.main(verbosity=2)
