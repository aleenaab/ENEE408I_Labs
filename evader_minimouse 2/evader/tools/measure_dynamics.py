#!/usr/bin/env python3
"""Measure TurtleBot3 Burger dynamics from /odom (ROS 1 port of test_move.py).

Replaces the stopwatch measurements from the Week 9 report with odometry logs.
The escape planner needs these numbers: top speed, turn rate, how long the robot
takes to react to a command, how fast it accelerates/brakes, and how long a
0.25 m "sideways stance" dodge really takes from rest.

Tests (each followed by a settle period with zero velocity):
  linear   forward then backward at each fraction of 0.22 m/s (robot ends near the start)
  angular  counter-clockwise then clockwise at each fraction of 2.84 rad/s
  dodge    full speed forward until 0.25 m travelled, then full speed back (repeated)

Safety: forward/backward motion stops if the LiDAR sees anything closer than
~clearance in the direction of travel. Ctrl+C always sends zero velocity.
Give the robot ~1 m of free space in front and behind.

Usage on the Pi (with turtlebot3_robot.launch running):
    rosrun evader measure_dynamics.py
    rosrun evader measure_dynamics.py _tests:=dodge _dodge_repeats:=5
Outputs ~/evader_logs/dynamics_<time>.csv (raw) and dynamics_<time>.yaml (summary).
"""
import csv
import math
import os
import statistics
import threading
import time

import rospy
import yaml
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan

MAX_LINEAR = 0.22    # m/s, Burger spec
MAX_ANGULAR = 2.84   # rad/s, Burger spec


def yaw_from_quat(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


class Test:
    def __init__(self, name, kind, v=0.0, w=0.0, duration=None, distance=None):
        self.name, self.kind = name, kind
        self.v, self.w = v, w
        self.duration, self.distance = duration, distance
        self.t_start = self.t_end = None
        self.aborted = ""
        self.result = {}


class DynamicsTester:
    def __init__(self):
        self.lin_fracs = rospy.get_param("~linear_fractions", [0.25, 0.5, 0.75, 1.0])
        self.ang_fracs = rospy.get_param("~angular_fractions", [0.25, 0.5, 0.75, 1.0])
        self.lin_dur = float(rospy.get_param("~linear_duration", 2.5))
        self.ang_dur = float(rospy.get_param("~angular_duration", 3.0))
        self.settle = float(rospy.get_param("~settle", 2.0))
        self.dodge_dist = float(rospy.get_param("~dodge_distance", 0.25))
        self.dodge_repeats = int(rospy.get_param("~dodge_repeats", 3))
        self.clearance = float(rospy.get_param("~clearance", 0.35))
        self.require_scan = bool(rospy.get_param("~require_scan", True))
        self.out_dir = os.path.expanduser(rospy.get_param("~out_dir", "~/evader_logs"))
        kinds = [k.strip() for k in str(rospy.get_param("~tests", "linear,angular,dodge")).split(",")]

        self.tests = self.build_tests(kinds)
        self.lock = threading.Lock()
        self.rows = []                 # raw odom log
        self.pose = None               # (t, x, y, yaw)
        self.cmd = (0.0, 0.0)
        self.test_idx = -1
        self.phase = "idle"
        self.front = self.back = None
        self.scan_time = None

        self.pub = rospy.Publisher("/cmd_vel", Twist, queue_size=1)
        rospy.Subscriber("/odom", Odometry, self.odom_cb, queue_size=50)
        rospy.Subscriber("/scan", LaserScan, self.scan_cb, queue_size=1)
        rospy.on_shutdown(self.stop_robot)

    def build_tests(self, kinds):
        tests = []
        if "linear" in kinds:
            for f in self.lin_fracs:
                v = MAX_LINEAR * f
                tests.append(Test("forward %d%%" % (100 * f), "linear", v=v, duration=self.lin_dur))
                tests.append(Test("backward %d%%" % (100 * f), "linear", v=-v, duration=self.lin_dur))
        if "angular" in kinds:
            for f in self.ang_fracs:
                w = MAX_ANGULAR * f
                tests.append(Test("ccw %d%%" % (100 * f), "angular", w=w, duration=self.ang_dur))
                tests.append(Test("cw %d%%" % (100 * f), "angular", w=-w, duration=self.ang_dur))
        if "dodge" in kinds:
            for i in range(self.dodge_repeats):
                tests.append(Test("dodge fwd #%d" % (i + 1), "dodge", v=MAX_LINEAR, distance=self.dodge_dist))
                tests.append(Test("dodge back #%d" % (i + 1), "dodge", v=-MAX_LINEAR, distance=self.dodge_dist))
        return tests

    # ------------------------------------------------------------------ callbacks
    def odom_cb(self, msg):
        p = msg.pose.pose
        t = msg.header.stamp.to_sec()
        yaw = yaw_from_quat(p.orientation)
        with self.lock:
            self.pose = (t, p.position.x, p.position.y, yaw)
            self.rows.append([t, self.test_idx, self.phase, self.cmd[0], self.cmd[1],
                              p.position.x, p.position.y, yaw,
                              msg.twist.twist.linear.x, msg.twist.twist.angular.z])

    def scan_cb(self, scan):
        front, back = [], []
        for i, r in enumerate(scan.ranges):
            if not (math.isfinite(r) and scan.range_min <= r <= scan.range_max and r > 0.0):
                continue
            a = wrap(scan.angle_min + i * scan.angle_increment)
            if abs(a) <= math.radians(25):
                front.append(r)
            elif abs(wrap(a - math.pi)) <= math.radians(25):
                back.append(r)
        with self.lock:
            self.front = min(front) if front else float("inf")
            self.back = min(back) if back else float("inf")
            self.scan_time = time.monotonic()

    # ------------------------------------------------------------------ motion
    def send(self, v, w):
        with self.lock:
            self.cmd = (v, w)
        msg = Twist()
        msg.linear.x, msg.angular.z = v, w
        self.pub.publish(msg)

    def stop_robot(self):
        for _ in range(5):
            try:
                self.pub.publish(Twist())
            except rospy.ROSException:
                break
            time.sleep(0.03)

    def blocked(self, v):
        if v == 0.0:
            return ""
        with self.lock:
            front, back, scan_time = self.front, self.back, self.scan_time
        if scan_time is None or time.monotonic() - scan_time > 1.0:
            return "no recent /scan" if self.require_scan else ""
        dist = front if v > 0 else back
        if dist < self.clearance:
            return "obstacle %.2f m %s" % (dist, "ahead" if v > 0 else "behind")
        return ""

    def run(self):
        rospy.loginfo("Waiting for /odom ...")
        while not rospy.is_shutdown() and self.pose is None:
            rospy.sleep(0.1)
        if rospy.is_shutdown():
            return
        rospy.loginfo("%d tests. Clear ~1 m around the robot. Starting in 5 s (Ctrl+C to abort).",
                      len(self.tests))
        rospy.sleep(5.0)

        rate = rospy.Rate(50)
        for idx, test in enumerate(self.tests):
            if rospy.is_shutdown():
                break
            # settle
            with self.lock:
                self.test_idx, self.phase = idx, "settle"
            settle_end = time.monotonic() + self.settle
            while not rospy.is_shutdown() and time.monotonic() < settle_end:
                self.send(0.0, 0.0)
                rate.sleep()

            reason = self.blocked(test.v)
            if reason:
                test.aborted = reason
                rospy.logwarn("SKIP %s: %s", test.name, reason)
                continue

            rospy.loginfo("%2d/%d %-16s v=%+.3f m/s w=%+.3f rad/s", idx + 1, len(self.tests),
                          test.name, test.v, test.w)
            with self.lock:
                self.phase = "run"
                start_pose = self.pose
            test.t_start = rospy.Time.now().to_sec()
            while not rospy.is_shutdown():
                reason = self.blocked(test.v)
                if reason:
                    test.aborted = reason
                    rospy.logwarn("ABORT %s: %s", test.name, reason)
                    break
                now = rospy.Time.now().to_sec()
                if test.duration is not None and now - test.t_start >= test.duration:
                    break
                if test.distance is not None:
                    with self.lock:
                        pose = self.pose
                    if math.hypot(pose[1] - start_pose[1], pose[2] - start_pose[2]) >= test.distance:
                        break
                    if now - test.t_start > 10.0:
                        test.aborted = "distance not reached in 10 s"
                        break
                self.send(test.v, test.w)
                rate.sleep()
            test.t_end = rospy.Time.now().to_sec()
            with self.lock:
                self.phase = "brake"
            self.send(0.0, 0.0)

        # final settle so the last braking is logged
        end = time.monotonic() + self.settle
        while not rospy.is_shutdown() and time.monotonic() < end:
            self.send(0.0, 0.0)
            rospy.sleep(0.02)
        self.stop_robot()


# ---------------------------------------------------------------------- analysis
def velocities(rows):
    """Body-frame v and w from consecutive odom poses, 3-sample smoothed. rows: (t, x, y, yaw)."""
    out = []
    for a, b in zip(rows, rows[1:]):
        dt = b[0] - a[0]
        if dt <= 1e-4:
            continue
        yaw = 0.5 * (a[3] + b[3]) if abs(b[3] - a[3]) < math.pi else a[3]
        ds = (b[1] - a[1]) * math.cos(yaw) + (b[2] - a[2]) * math.sin(yaw)
        out.append((0.5 * (a[0] + b[0]), ds / dt, wrap(b[3] - a[3]) / dt))
    smooth = []
    for i in range(len(out)):
        window = out[max(0, i - 1):i + 2]
        smooth.append((out[i][0], sum(r[1] for r in window) / len(window),
                       sum(r[2] for r in window) / len(window)))
    return smooth


def first_time(samples, t0, predicate):
    for t, value in samples:
        if t >= t0 and predicate(value):
            return t - t0
    return None


def analyse(tester):
    rows = tester.rows
    for idx, test in enumerate(tester.tests):
        if test.t_start is None:
            continue
        nxt = tester.tests[idx + 1].t_start if idx + 1 < len(tester.tests) and \
            tester.tests[idx + 1].t_start else test.t_end + tester.settle
        window = [(r[0], r[5], r[6], r[7]) for r in rows if test.t_start - 0.2 <= r[0] <= nxt]
        if len(window) < 5:
            test.result = {"error": "too few odom samples"}
            continue
        vel = velocities(window)
        angular = test.kind == "angular"
        cmd = test.w if angular else test.v
        sign = 1.0 if cmd >= 0 else -1.0
        sig = [(t, sign * (w if angular else v)) for t, v, w in vel]
        run = [(t, s) for t, s in sig if test.t_start <= t <= test.t_end]
        if not run:
            continue
        tail = [s for t, s in run if t >= test.t_start + 0.6 * (test.t_end - test.t_start)]
        steady = statistics.median(tail) if tail else max(s for _, s in run)
        res = {"commanded": round(abs(cmd), 4), "steady": round(steady, 4),
               "ratio": round(steady / abs(cmd), 3) if cmd else None,
               "run_time": round(test.t_end - test.t_start, 3)}
        res["delay"] = first_time(run, test.t_start, lambda s: s > 0.1 * abs(cmd))
        t10 = first_time(run, test.t_start, lambda s: s > 0.1 * steady)
        t90 = first_time(run, test.t_start, lambda s: s > 0.9 * steady)
        res["t90"] = t90
        if t10 is not None and t90 is not None and t90 > t10:
            res["accel"] = round(0.8 * steady / (t90 - t10), 3)
        brake = [(t, s) for t, s in sig if t >= test.t_end]
        stop_t = first_time(brake, test.t_end, lambda s: s < 0.1 * max(steady, 1e-3))
        res["stop_time"] = stop_t
        # distance (or angle) travelled during the run and after the stop command
        start = min(window, key=lambda r: abs(r[0] - test.t_start))
        at_end = min(window, key=lambda r: abs(r[0] - test.t_end))
        final = window[-1]
        if angular:
            res["angle_run_deg"] = round(math.degrees(abs(wrap(at_end[3] - start[3]))), 1)
            res["angle_brake_deg"] = round(math.degrees(abs(wrap(final[3] - at_end[3]))), 1)
        else:
            res["dist_run"] = round(math.hypot(at_end[1] - start[1], at_end[2] - start[2]), 3)
            res["dist_brake"] = round(math.hypot(final[1] - at_end[1], final[2] - at_end[2]), 3)
        for key in ("delay", "t90", "stop_time"):
            if res[key] is not None:
                res[key] = round(res[key], 3)
        if test.aborted:
            res["aborted"] = test.aborted
        test.result = res


def summarise(tester):
    def pick(kind, key, name_prefix=None):
        vals = [t.result.get(key) for t in tester.tests
                if t.kind == kind and t.result.get(key) is not None and not t.aborted
                and (name_prefix is None or t.name.startswith(name_prefix))]
        return vals

    def med(vals):
        return round(statistics.median(vals), 4) if vals else None

    full_lin = [t.result["steady"] for t in tester.tests if t.kind == "linear" and "100%" in t.name
                and "steady" in t.result and not t.aborted]
    full_ang = [t.result["steady"] for t in tester.tests if t.kind == "angular" and "100%" in t.name
                and "steady" in t.result and not t.aborted]
    return {
        "v_max": med(full_lin),
        "w_max": med(full_ang),
        "linear_delay": med(pick("linear", "delay") + pick("dodge", "delay")),
        "linear_accel": med(pick("linear", "accel")),
        "linear_stop_time": med(pick("linear", "stop_time")),
        "linear_brake_dist_at_max": med([t.result["dist_brake"] for t in tester.tests
                                         if t.kind == "linear" and "100%" in t.name
                                         and "dist_brake" in t.result]),
        "angular_delay": med(pick("angular", "delay")),
        "angular_accel": med(pick("angular", "accel")),
        "angular_stop_time": med(pick("angular", "stop_time")),
        "time_90deg_at_max": round((math.pi / 2) / med(full_ang), 3) if full_ang else None,
        "dodge_time": med(pick("dodge", "run_time")),
        "dodge_distance": tester.dodge_dist,
    }


def save(tester, summary):
    os.makedirs(tester.out_dir, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    csv_path = os.path.join(tester.out_dir, "dynamics_%s.csv" % stamp)
    with open(csv_path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["t", "test_idx", "phase", "cmd_v", "cmd_w", "x", "y", "yaw", "odom_v", "odom_w"])
        writer.writerows(tester.rows)
    yaml_path = os.path.join(tester.out_dir, "dynamics_%s.yaml" % stamp)
    with open(yaml_path, "w") as handle:
        yaml.safe_dump({"summary": summary,
                        "tests": {t.name: t.result for t in tester.tests if t.result}},
                       handle, sort_keys=False)
    return csv_path, yaml_path


def main():
    rospy.init_node("measure_dynamics")
    tester = DynamicsTester()
    try:
        tester.run()
    except rospy.ROSInterruptException:
        pass
    finally:
        tester.stop_robot()
    if not tester.rows:
        print("No odometry recorded.")
        return
    analyse(tester)
    summary = summarise(tester)
    print("\n%-16s %8s %8s %6s %7s %7s %7s %9s" % ("test", "cmd", "steady", "ratio", "delay",
                                                   "t90", "stop", "run/brake"))
    for t in tester.tests:
        r = t.result
        if not r or "steady" not in r:
            print("%-16s %s" % (t.name, t.aborted or r.get("error", "not run")))
            continue
        extra = ("%s/%s deg" % (r["angle_run_deg"], r["angle_brake_deg"]) if "angle_run_deg" in r
                 else "%s/%s m" % (r["dist_run"], r["dist_brake"]))
        print("%-16s %8.3f %8.3f %6s %7s %7s %7s %9s %s" % (
            t.name, r["commanded"], r["steady"], r["ratio"], r["delay"], r["t90"],
            r["stop_time"], extra, ("ABORTED: " + t.aborted) if t.aborted else ""))
    print("\nSummary (copy into the planner config):")
    print(yaml.safe_dump(summary, sort_keys=False))
    paths = save(tester, summary)
    print("Saved %s and %s" % paths)


if __name__ == "__main__":
    main()
