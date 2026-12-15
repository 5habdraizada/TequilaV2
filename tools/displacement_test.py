#!/usr/bin/env python3
"""
tools/displacement_test.py — does the camera measure a known move correctly?

You decide when each picture is taken. Put two tape marks on the floor a known
distance apart, stop main.py (only one program can hold the camera), then:

    python3 tools/displacement_test.py --dist 0.30

Stand the robot on the first mark, press Enter, wait for "PICTURE TAKEN", move
it to the second mark, press Enter, and so on back and forth. q + Enter ends
the test and prints the average. The wheels are never driven.

It uses the robot's own camera pipeline, depth step and frame matcher, so the
numbers are the ones the map is built from.
"""

import argparse
import os
import signal
import sys
import time

import cv2
import numpy as np

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for _p in (_ROOT, os.path.join(_ROOT, "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import tequila.config as cfg
from depth_probe import GST_PIPELINE, apply_rb3_overrides

MAX_ROT_DEG = 3.0     # more than this and the robot was set down crooked
MIN_MOVES   = 4       # fewer than this cannot separate a bias from scatter
MAX_SPREAD  = 0.10    # scatter / average above which a scale would be a guess
GOOD_ERROR  = 0.10    # the depth model is not better than this


def discard_typed() -> None:
    """Drop keys pressed while the last picture was being worked out.

    A double-tapped Enter would otherwise sit in the terminal and take the next
    picture by itself, while the robot is in the user's hands.
    """
    try:
        import termios
        termios.tcflush(sys.stdin, termios.TCIFLUSH)
    except Exception:      # not a terminal (or not Linux): nothing to drop
        pass


def take_picture(cap, skip: int) -> np.ndarray:
    """A frame exposed after this call, not one buffered before it."""
    for _ in range(skip):
        cap.read()
    for _ in range(30):
        ok, frame = cap.read()
        if ok and frame is not None and float(frame.mean()) >= cfg.MIN_FRAME_BRIGHTNESS:
            return frame
        time.sleep(0.05)
    raise RuntimeError("The camera is open but only returns empty or black frames")


def measure(prev: dict, curr: dict) -> dict:
    """Camera motion from prev to curr, as NavmeshThread would estimate it."""
    from tequila.odometry import vo_align
    R, t, inliers = vo_align(prev["img"], prev["depth"], curr["img"],
                             prev["focal"], prev["cx"], prev["cy"])
    if R is None:
        return {"ok": False, "why": f"pictures could not be matched ({inliers} points)"}
    shift = float(np.linalg.norm(t))
    rot   = float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))
    m = {"ok": True, "why": "", "shift": shift, "rot": rot, "inliers": inliers,
         "forward": float(-t[2]), "left": float(-t[0]), "up": float(t[1])}
    if shift < 0.05:
        m.update(ok=False, why="the robot did not move")
    elif rot > MAX_ROT_DEG:
        m.update(ok=False, why=f"turned {rot:.1f}°, set it down straighter")
    return m


def summarise(shifts: list[float], dist: float) -> None:
    print("\n" + "=" * 62)
    if not shifts:
        print("No usable moves were measured.")
        return
    v      = np.array(shifts)
    mean   = float(v.mean())
    spread = float(v.std(ddof=1)) if len(v) > 1 else 0.0
    error  = mean / dist - 1
    print(f"moves counted : {len(v)}")
    print(f"true distance : {dist:.3f} m")
    print(f"camera says   : {mean:.3f} m on average  "
          f"({v.min():.3f} to {v.max():.3f}, spread ±{spread:.3f})")
    print(f"error         : {error * 100:+.0f}%")
    print()
    if len(v) < MIN_MOVES:
        print(f"Too few moves to conclude anything; do at least {MIN_MOVES}.")
    elif spread / mean > MAX_SPREAD:
        print("The readings disagree with each other, so this is not a scale error.")
        print("Leave DEPTH_SCALE alone.")
    elif abs(error) <= GOOD_ERROR:
        print("Good: as accurate as the depth model gets. Nothing to change.")
    else:
        k = dist / mean
        print(f"Consistently too {'long' if error > 0 else 'short'}. "
              "The scale that would fit THIS view:")
        print(f"    DEPTH_SCALE  = {cfg.DEPTH_SCALE * k:.4f}   (now {cfg.DEPTH_SCALE})")
        if cfg.DEPTH_OFFSET:
            print(f"    DEPTH_OFFSET = {cfg.DEPTH_OFFSET * k:+.4f}   (now {cfg.DEPTH_OFFSET:+})")
        print("The model's error changes with what is in view, so repeat the test")
        print("facing something else before changing robot_deploy/rb3/config.py.")


def run(cap, infer, skip: int = 5, ask=None) -> list[float]:
    """The press-Enter loop. Returns the shifts that counted."""
    ask = ask or input
    shifts: list[float] = []
    prev = None
    n    = 0
    while True:
        discard_typed()
        where = "Robot on a mark and standing still?" if prev is None else \
                "Robot on the other mark and standing still?"
        try:
            if ask(f"\n{where} Enter = take picture, q = finish: ").strip().lower() == "q":
                break
        except (EOFError, KeyboardInterrupt):
            print()
            break

        print("  hold still...", flush=True)
        frame = take_picture(cap, skip)
        n += 1
        print(f"\a  >>> PICTURE {n} TAKEN — you can move the robot now <<<", flush=True)

        img, depth, focal, cx, cy = infer(frame)
        curr = {"img": img, "depth": depth, "focal": focal, "cx": cx, "cy": cy}
        if prev is not None:
            m = measure(prev, curr)
            if "shift" in m:
                way = "forward" if m["forward"] > 0 else "back"
                print(f"  moved {m['shift']:.3f} m {way}   "
                      f"(sideways {abs(m['left']):.3f}, up/down {abs(m['up']):.3f}, "
                      f"turned {m['rot']:.1f}°, {m['inliers']} points)")
            if m["ok"]:
                shifts.append(m["shift"])
                print(f"  counted: {len(shifts)} so far, average {np.mean(shifts):.3f} m")
            else:
                print(f"  NOT COUNTED: {m['why']}")
        else:
            seen = depth[depth > 0]
            if seen.size:
                print(f"  typical distance to what it sees: {np.median(seen):.2f} m")
        prev = curr
    return shifts


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Measure a known move with the camera, one Enter per picture.",
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--dist", type=float, default=0.30, metavar="M",
                    help="true distance between the two marks, metres (default 0.30)")
    args = ap.parse_args()
    if args.dist < 0.05:
        ap.error("--dist is in metres: 30 cm is 0.30")

    if not apply_rb3_overrides():
        print("[cfg] RB3 config not found — using tequila/config.py")
    from tequila.depth import load_model, run_inference

    def _terminate(*_):              # `kill` must release the camera too
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, _terminate)

    cap = None
    try:
        print("Loading the depth model...")
        model = load_model("cpu")
        cap = cv2.VideoCapture(GST_PIPELINE, cv2.CAP_GSTREAMER)
        if not cap.isOpened():
            print("Cannot open the camera. Stop main.py first; if nothing is using it:\n"
                  "    sudo systemctl restart cam-server")
            return 1
        shifts = run(cap, lambda frame: run_inference(frame, model))
        summarise(shifts, args.dist)
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        if cap is not None:
            cap.release()
            print("\nCamera released.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
