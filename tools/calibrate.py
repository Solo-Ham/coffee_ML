"""
tools/calibrate.py -- one-off calibration of focus and gain for the C920 profile.
Run from the coffee_pipeline folder. Output goes to ~/coffee_data/calib/.

FOCUS TARGET (important): use a flat, high-detail target such as a newspaper or a page of
printed text, fixed on a wall. Put the camera square-on at the measured distance
(from the lens face) so the target fills the CENTER of the frame and NOTHING far away is
visible in the center box. Keep the camera and target still during each sweep.

  python3 tools/calibrate.py focus --dist 45
  python3 tools/calibrate.py focus --dist 60
  python3 tools/calibrate.py focus --dist 75
  python3 tools/calibrate.py focus-combine
  python3 tools/calibrate.py gain
Options for focus: --roi 0.3  (fraction of the frame, centered, used for scoring)
"""
import argparse
import csv
import glob
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from camera_config import PROFILE, _ctrl_info, _run, open_camera  # noqa: E402

OUT = os.path.expanduser("~/coffee_data/calib")


def grab(cap, n):
    im = None
    for _ in range(n):
        ok, f = cap.read()
        if ok:
            im = f
    if im is None:
        raise RuntimeError("No frames from camera")
    return im


def roi_sharpness(im, roi):
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    h, w = g.shape
    y0, x0 = int(h * (1 - roi) / 2), int(w * (1 - roi) / 2)
    return float(cv2.Laplacian(g[y0:h - y0, x0:w - x0], cv2.CV_64F).var())


def measure(cap, v, roi):
    _run([f"--set-ctrl=focus_absolute={v}"])
    grab(cap, 12)                                        # let the lens move and settle
    return float(np.median([roi_sharpness(grab(cap, 1), roi) for _ in range(5)]))


def cmd_focus(a):
    os.makedirs(OUT, exist_ok=True)
    cap = open_camera()
    rng = _ctrl_info()["focus_absolute"]
    lo, hi, st = rng["min"], rng["max"], max(1, rng.get("step", 1))
    stride = max(st, ((hi - lo) // 20) // st * st)
    print(f"focus_absolute range {lo}..{hi}; coarse pass every {stride}")
    pts = {}
    for v in range(lo, hi + 1, stride):
        pts[v] = measure(cap, v, a.roi)
        print(f"  focus {v:4d}   sharpness {pts[v]:8.1f}")
    coarse_best = max(pts, key=pts.get)
    fine = max(st, stride // 8)
    print(f"fine pass around {coarse_best} every {fine}")
    for v in range(max(lo, coarse_best - stride), min(hi, coarse_best + stride) + 1, fine):
        if v not in pts:
            pts[v] = measure(cap, v, a.roi)
            print(f"  focus {v:4d}   sharpness {pts[v]:8.1f}")
    best = max(pts, key=pts.get)
    path = os.path.join(OUT, f"focus_{a.dist}cm.csv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["focus", "sharpness"])
        w.writerows((k, round(pts[k], 1)) for k in sorted(pts))
    _run([f"--set-ctrl=focus_absolute={best}"])
    grab(cap, 12)
    cv2.imwrite(os.path.join(OUT, f"focus_{a.dist}cm_best.jpg"), grab(cap, 1))
    print(f"\nPeak at focus_absolute={best} for {a.dist} cm. Saved {path}")
    if best <= lo + stride or best >= hi - stride:
        print("WARNING: the peak is at the EDGE of the focus range. The center box is "
              "probably dominated by something far away or too close. Fill the center "
              "with the flat target, remove anything behind it, and rerun.")
    cap.release()


def cmd_combine(a):
    files = sorted(glob.glob(os.path.join(OUT, "focus_*cm.csv")))
    if len(files) < 2:
        sys.exit("Need focus sweeps at 2+ distances first.")
    grid = np.arange(0, 1024, 5)
    curves, edge = {}, []
    for fp in files:
        rows = list(csv.reader(open(fp)))[1:]
        x = np.array([int(r[0]) for r in rows], float)
        y = np.array([float(r[1]) for r in rows])
        peak_x = x[y.argmax()]
        if peak_x <= x.min() + 60 or peak_x >= x.max() - 60:
            edge.append(os.path.basename(fp))
        inside = (grid >= x.min()) & (grid <= x.max())
        c = np.full(grid.shape, np.nan)
        c[inside] = np.interp(grid[inside], x, y) / y.max()
        curves[os.path.basename(fp)] = c
        print(f"{os.path.basename(fp):18s} peak at focus {int(peak_x)}")
    if edge:
        print(f"\nWARNING: peak at the range edge in {edge}. Redo those sweeps with a "
              "flat target filling the center box; results below are not reliable.")
    stack = np.vstack(list(curves.values()))
    worst = np.nanmin(stack, axis=0)
    ok = ~np.isnan(stack).any(axis=0)
    if not ok.any():
        sys.exit("The sweeps share no common focus range.")
    i = int(np.nanargmax(np.where(ok, worst, -1)))
    print(f"\nBest compromise: focus_absolute = {int(grid[i])}  (worst case {worst[i]:.2f})")
    print("Good: one fixed focus covers all distances." if worst[i] >= 0.7 else
          "Below 0.70: one focus value does not cover the whole band. "
          "Tighten the distance band, or send me the numbers.")


def cmd_gain(a):
    os.makedirs(OUT, exist_ok=True)
    cap = open_camera()
    rng = _ctrl_info()["gain"]
    steps = sorted({g for g in (60, 100, 140, 180, 220) if rng["min"] <= g <= rng["max"]}
                   | {rng["max"]})
    print(f"gain range {rng['min']}..{rng['max']}; testing {steps}")
    print("gain   median_gray   noise_index  (relative; higher = grainier)")
    for g in steps:
        _run([f"--set-ctrl=gain={g}"])
        im = grab(cap, 15)
        gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        noise = 1.4826 * float(np.median(np.abs(cv2.Laplacian(gray, cv2.CV_64F))))
        print(f"{g:4d}   {np.median(gray):10.0f}   {noise:10.2f}")
        cv2.imwrite(os.path.join(OUT, f"gain_{g:03d}.jpg"), im)
        h, w = gray.shape
        cv2.imwrite(os.path.join(OUT, f"gain_{g:03d}_crop.jpg"),
                    im[h // 2 - 150:h // 2 + 150, w // 2 - 200:w // 2 + 200])
    _run([f"--set-ctrl=gain={PROFILE['gain']}"])
    print(f"\nOpen the *_crop.jpg files in {OUT} at 100% on a leaf vein.")
    print("gain_max = the highest value BEFORE grain visibly eats the vein detail.")
    cap.release()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("focus")
    f.add_argument("--dist", required=True, help="target distance from lens face, cm")
    f.add_argument("--roi", type=float, default=0.3, help="centered scoring box, fraction of frame")
    sub.add_parser("focus-combine")
    sub.add_parser("gain")
    a = p.parse_args()
    {"focus": cmd_focus, "focus-combine": cmd_combine, "gain": cmd_gain}[a.cmd](a)
