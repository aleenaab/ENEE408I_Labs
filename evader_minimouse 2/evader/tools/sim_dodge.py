#!/usr/bin/env python3
"""Simulated dodge success rate vs ball speed (no ROS, runs on a laptop).

Runs the real tracker + brain (threat, planner, controller, ICP) in sim.SimWorld against
balls rolled at the robot, and prints a table for the report / for tuning.

    python3 tools/sim_dodge.py                                  # default sweep
    python3 tools/sim_dodge.py --speeds 0.5 1.0 1.5 --trials 20
    python3 tools/sim_dodge.py --bearing 90 --spread 25          # balls from the camera side (left)
    python3 tools/sim_dodge.py --bearing 0 --spread 180          # from anywhere (LiDAR-only behind)
    python3 tools/sim_dodge.py --set threat.margin=0.08 --set brain.min_track_age=0.3
    python3 tools/sim_dodge.py --dynamics ~/evader_logs/dynamics_XXXX.yaml   # measured robot numbers

"Hit" = the ball's centre came within contact_radius + ball radius of the robot's centre.
Simulated sensors are idealised (no lighting problems or missed detections), so real
success rates will be lower: use this to compare settings, not to promise numbers.
"""
import argparse
import math
import os
import sys
import time

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from evader import brain, motion, planner, sim, threat, tracking  # noqa: E402


def build(overrides, dynamics):
    groups = {"brain": {}, "threat": {}, "planner": {}, "tracker": {}, "robot": {}, "sim": {}}
    for item in overrides:
        key, value = item.split("=", 1)
        group, name = key.split(".", 1)
        groups[group][name] = yaml.safe_load(value)
    robot = dict(groups["robot"])
    if dynamics:
        with open(os.path.expanduser(dynamics)) as handle:
            summary = (yaml.safe_load(handle) or {}).get("summary", {})
        robot.update({k: v for k, v in summary.items() if v is not None})
    return groups, robot


def make_world(groups, robot, seed, ball_radius):
    model = motion.RobotModel.from_dict(robot)
    tp = threat.ThreatParams.from_dict(dict({"robot_radius": model.radius, "ball_radius": ball_radius},
                                            **groups["threat"]))
    b = brain.EvaderBrain(brain.BrainParams.from_dict(groups["brain"]), model, None, tp,
                          planner.PlannerParams.from_dict(groups["planner"]))
    tr = tracking.MultiTracker(tracking.TrackerParams.from_dict(groups["tracker"]))
    cfg = sim.SimConfig(seed=seed, **groups["sim"])
    return sim.SimWorld(cfg, b, tr)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--speeds", type=float, nargs="+", default=[0.3, 0.5, 0.7, 0.9, 1.1, 1.3, 1.5, 2.0])
    ap.add_argument("--trials", type=int, default=12)
    ap.add_argument("--distance", type=float, nargs=2, default=[2.6, 3.2], help="launch distance range (m)")
    ap.add_argument("--bearing", type=float, default=90.0, help="centre launch bearing, deg (90 = robot's left)")
    ap.add_argument("--spread", type=float, default=25.0, help="+- deg around the bearing")
    ap.add_argument("--miss", type=float, default=0.05, help="+- m of random aim error")
    ap.add_argument("--ball-diameter", type=float, default=0.22)
    ap.add_argument("--set", action="append", default=[], metavar="group.key=value",
                    help="override a parameter (groups: brain, threat, planner, tracker, robot, sim)")
    ap.add_argument("--dynamics", help="dynamics_*.yaml from measure_dynamics.py")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--verbose", action="store_true", help="print every trial's state sequence")
    args = ap.parse_args()

    groups, robot = build(args.set, args.dynamics)
    rng = np.random.default_rng(args.seed)
    print("robot model:", motion.RobotModel.from_dict(robot))
    if args.set:
        print("overrides:", ", ".join(args.set))
    print("\n%6s %8s %8s %9s %11s %11s %9s" % ("speed", "dodged", "hit", "shield", "min gap cm",
                                               "home err cm", "reaction"))
    started = time.time()
    totals = []
    for speed in args.speeds:
        hits = shields = 0
        gaps, home_errs, reactions = [], [], []
        for trial in range(args.trials):
            seed = int(rng.integers(1 << 30))
            world = make_world(groups, robot, seed, args.ball_diameter / 2)
            local = np.random.default_rng(seed)
            ball = sim.aimed_ball((0.0, 0.0), local.uniform(*args.distance),
                                  args.bearing + local.uniform(-args.spread, args.spread), speed,
                                  miss=local.uniform(-args.miss, args.miss), radius=args.ball_diameter / 2)
            duration = 4.0 + 3.5 / max(speed, 0.2) + 10.0
            result = world.run([ball], duration)
            hits += result.hit
            shields += result.shield_used
            gaps.append(result.min_gap)
            home_errs.append(result.home_error)
            if result.first_move_after_launch is not None:
                reactions.append(result.first_move_after_launch)
            if args.verbose:
                print("   v=%.1f trial %2d: %s gap %+.2f m, end %s, home err %.1f cm | %s" % (
                    speed, trial, "HIT " if result.hit else "ok  ", result.min_gap, result.final_state,
                    100 * result.home_error, " ".join(result.states)))
        n = args.trials
        totals.append((speed, n - hits, n))
        print("%6.2f %5d/%-2d %5d/%-2d %6d/%-2d %11.1f %11.1f %8.2fs" % (
            speed, n - hits, n, hits, n, shields, n, 100 * float(np.median(gaps)),
            100 * float(np.median(home_errs)), float(np.median(reactions)) if reactions else float("nan")))
    print("\n(%d trials in %.0f s; min gap / home error / reaction are medians; reaction = launch "
          "to first motion command)" % (len(args.speeds) * args.trials, time.time() - started))


if __name__ == "__main__":
    main()
