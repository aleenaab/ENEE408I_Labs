#!/usr/bin/env python3
"""Interactive HSV threshold tuner for the ball (no ROS needed).

Uses exactly the same detection code as the robot (evader.vision), so what you
see here is what ball_detector will do.

Sources (pick one):
  --device 0                       a webcam plugged into this computer
  --url http://ROBOT_IP:8080/stream?topic=/camera/image_raw&type=mjpeg
                                   the robot camera via web_video_server
                                   (roslaunch evader perception.launch web_video:=true)
  --image photo.jpg                a still image

Keys:  click = print HSV of the clicked spot   s = print/save YAML   p = pause   q = quit
Tips:  tune in the real room lighting; put other red-ish things in view and make
       sure they are rejected; check the ball near and far.
"""
import argparse
import os
import sys

import cv2
import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from evader import vision  # noqa: E402

WINDOW = "hsv_tuner (left: detection, right: mask)"
SLIDERS = [  # name, max
    ("band1 H lo", 179), ("band1 H hi", 179),
    ("band2 on", 1), ("band2 H lo", 179), ("band2 H hi", 179),
    ("S lo", 255), ("S hi", 255), ("V lo", 255), ("V hi", 255),
    ("min area", 2000), ("min fill %", 100), ("min circ %", 100),
]


def load_params(path):
    if path and os.path.isfile(path):
        with open(path) as handle:
            cfg = yaml.safe_load(handle) or {}
        return vision.DetectorParams.from_dict(cfg.get("camera_detector", {}))
    return vision.DetectorParams()


def init_sliders(params):
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    bands = params.hsv_ranges
    b1 = bands[0]
    b2 = bands[1] if len(bands) > 1 else [170, b1[1], b1[2], 179, b1[4], b1[5]]
    initial = {
        "band1 H lo": b1[0], "band1 H hi": b1[3],
        "band2 on": 1 if len(bands) > 1 else 0, "band2 H lo": b2[0], "band2 H hi": b2[3],
        "S lo": b1[1], "S hi": b1[4], "V lo": b1[2], "V hi": b1[5],
        "min area": int(params.min_area_px), "min fill %": int(100 * params.min_fill_ratio),
        "min circ %": int(100 * params.min_circularity),
    }
    for name, maximum in SLIDERS:
        cv2.createTrackbar(name, WINDOW, int(initial[name]), maximum, lambda _v: None)


def read_sliders(base):
    g = {name: cv2.getTrackbarPos(name, WINDOW) for name, _ in SLIDERS}
    s_lo, s_hi, v_lo, v_hi = g["S lo"], g["S hi"], g["V lo"], g["V hi"]
    ranges = [[g["band1 H lo"], s_lo, v_lo, g["band1 H hi"], s_hi, v_hi]]
    if g["band2 on"]:
        ranges.append([g["band2 H lo"], s_lo, v_lo, g["band2 H hi"], s_hi, v_hi])
    params = vision.DetectorParams(**{**base.__dict__})
    params.hsv_ranges = ranges
    params.min_area_px = float(g["min area"])
    params.min_fill_ratio = g["min fill %"] / 100.0
    params.min_circularity = g["min circ %"] / 100.0
    return params


def yaml_snippet(params):
    rows = "\n".join("    - [%s]" % ", ".join(str(int(x)) for x in row) for row in params.hsv_ranges)
    return ("camera_detector:\n  hsv_ranges:\n%s\n  min_area_px: %d\n  min_fill_ratio: %.2f\n"
            "  min_circularity: %.2f\n" % (rows, params.min_area_px, params.min_fill_ratio,
                                           params.min_circularity))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--device", type=int)
    src.add_argument("--url")
    src.add_argument("--image")
    parser.add_argument("--config", default=os.path.join(HERE, "..", "config", "evader.yaml"),
                        help="start from the thresholds in this yaml")
    parser.add_argument("--out", help="also write the tuned snippet to this file when pressing s")
    parser.add_argument("--width", type=int, default=320, help="resize frames to this width (match the robot)")
    args = parser.parse_args()

    base = load_params(args.config)
    init_sliders(base)

    capture = None
    still = None
    if args.image:
        still = cv2.imread(args.image)
        if still is None:
            sys.exit("Cannot read %s" % args.image)
    else:
        capture = cv2.VideoCapture(args.device if args.url is None else args.url)
        if not capture.isOpened():
            sys.exit("Cannot open video source")

    state = {"frame": None}

    def on_click(event, x, y, _flags, _param):
        frame = state["frame"]
        if event != cv2.EVENT_LBUTTONDOWN or frame is None or x >= frame.shape[1]:
            return
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        patch = hsv[max(0, y - 2):y + 3, max(0, x - 2):x + 3].reshape(-1, 3)
        h, s, v = np.median(patch, axis=0)
        print("clicked (%d,%d): H=%d S=%d V=%d" % (x, y, h, s, v))

    cv2.setMouseCallback(WINDOW, on_click)
    paused = False
    frame = None
    while True:
        if still is not None:
            frame = still.copy()
        elif not paused or frame is None:
            ok, grabbed = capture.read()
            if not ok:
                print("No frame from source")
                break
            frame = grabbed
        if frame.shape[1] != args.width:
            scale = args.width / float(frame.shape[1])
            frame = cv2.resize(frame, (args.width, int(round(frame.shape[0] * scale))))
        state["frame"] = frame

        params = read_sliders(base)
        cand, mask, candidates = vision.detect_ball(frame, params)
        view = frame.copy()
        text = "no ball" if cand is None else "r=%.1fpx fill=%.2f circ=%.2f" % (
            cand.radius, cand.fill_ratio, cand.circularity)
        vision.draw_overlay(view, cand, None, text + (" [PAUSED]" if paused else ""), candidates[1:])
        cv2.imshow(WINDOW, np.hstack([view, cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)]))

        key = cv2.waitKey(30) & 0xFF
        if key == ord("q"):
            break
        if key == ord("p"):
            paused = not paused
        if key == ord("s"):
            snippet = yaml_snippet(params)
            print("\n# paste into config/evader.yaml\n" + snippet)
            if args.out:
                with open(args.out, "w") as handle:
                    handle.write(snippet)
                print("written to", args.out)

    if capture is not None:
        capture.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
