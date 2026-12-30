"""
capture.py -- still-image data collection with the locked C920 profile.

Example:
  python3 capture.py --garden garden01 --session 2026-12-22_rowA_right_sun \
    --stage young --light sun --side right --dist 0.6 --height 0.5 --tilt -10
Stop with Ctrl+C.
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import time
from datetime import datetime

import cv2

from camera_config import (DEV, GAIN_CTRL, PROFILE, PROFILE_VERSION,
                           GainController, RESOLVED, open_camera)

p = argparse.ArgumentParser()
p.add_argument("--garden", required=True)
p.add_argument("--session", required=True)       # e.g. 2026-12-22_rowA_right_sun
p.add_argument("--stage", required=True)         # seedling / young / mid / mature / mixed
p.add_argument("--light", required=True)         # sun / shade / overcast / dappled
p.add_argument("--weather", default="dry")       # dry / dusty / dewy / wet
p.add_argument("--side", required=True)          # left / right
p.add_argument("--view", default="aisle")        # aisle / oblique / back
p.add_argument("--dist", required=True)          # lens face to outermost foliage, m
p.add_argument("--height", required=True)        # camera height, m
p.add_argument("--tilt", required=True)          # pitch in degrees, e.g. -10
p.add_argument("--rowgap", default="NA")         # row spacing, m
p.add_argument("--interval", type=float, default=0.4)
p.add_argument("--delay", type=int, default=10)
p.add_argument("--out", default=os.path.expanduser("~/coffee_data/raw"))
a = p.parse_args()

folder = os.path.join(a.out, a.garden, a.session)
os.makedirs(folder, exist_ok=True)
print(f"Saving to: {folder}")

cap = open_camera()                              # raises if the profile did not apply
ctrl = GainController()

# Record exactly what was used for this session.
with open(os.path.join(folder, "session.json"), "w") as f:
    json.dump({"profile_version": PROFILE_VERSION, "profile": PROFILE,
               "resolved_profile": RESOLVED, "gain_ctrl": GAIN_CTRL, "args": vars(a),
               "started": datetime.now().isoformat()}, f, indent=2)
with open(os.path.join(folder, "ctrls.txt"), "w") as f:
    f.write(subprocess.run(["v4l2-ctl", "-d", DEV, "--list-ctrls"],
                           capture_output=True, text=True).stdout)

print(f"Starting in {a.delay} s...")
t0 = time.time()
try:
    while time.time() - t0 < a.delay:            # keep the gain controller warm
        ok, fr = cap.read()
        if ok:
            ctrl.update(fr, time.time())
except KeyboardInterrupt:
    cap.release()
    sys.exit("Cancelled before recording started.")
print("\aRECORDING  (Ctrl+C to stop)")

path = os.path.join(folder, "log.csv")
new = not os.path.exists(path)
log = open(path, "a", newline="")
w = csv.writer(log)
if new:
    w.writerow(["file", "time", "garden", "stage", "light", "weather", "side", "view",
                "dist_m", "height_m", "tilt_deg", "rowgap_m", "profile",
                "gain", "median", "clip_pct", "exp_state", "sharpness"])

# Continue numbering if this session folder already has images (never overwrite).
n = len([f for f in os.listdir(folder) if f.endswith(".jpg")])
saved, last, bad_reads = 0, 0.0, 0
reads, unsettled, t_report = 0, 0, 0.0

try:
    while True:
        ok, frame = cap.read()
        if not ok:
            bad_reads += 1
            if bad_reads > 100:
                raise RuntimeError("Camera stopped returning frames (cable or power?)")
            continue
        bad_reads = 0

        now = time.time()
        settled = ctrl.update(frame, now)
        reads += 1
        if not settled:
            unsettled += 1
        if now - t_report >= 2.0:                # heartbeat so silence means a real problem
            t_report = now
            print(f"  read={reads} saved={saved} unsettled={unsettled} gain={ctrl.gain} "
                  f"median={ctrl.med:.0f} clip={ctrl.clip:.1f}% {ctrl.state}")
        if settled and now - last >= a.interval:
            last = now
            sharp = cv2.Laplacian(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY),
                                  cv2.CV_64F).var()
            name = f"{a.session}_{n:05d}.jpg"
            if not cv2.imwrite(os.path.join(folder, name), frame,
                               [cv2.IMWRITE_JPEG_QUALITY, 95]):
                raise RuntimeError("Could not write image (disk full?)")
            w.writerow([name, datetime.now().isoformat(), a.garden, a.stage, a.light,
                        a.weather, a.side, a.view, a.dist, a.height, a.tilt, a.rowgap,
                        PROFILE_VERSION, ctrl.gain, round(ctrl.med, 1),
                        round(ctrl.clip, 2), ctrl.state, round(sharp, 1)])
            log.flush()
            n += 1
            saved += 1
            if saved % 25 == 0:
                print(f"\a{saved} frames  gain={ctrl.gain}  "
                      f"median={ctrl.med:.0f}  {ctrl.state}")
except KeyboardInterrupt:
    pass
finally:
    cap.release()
    log.close()
    print(f"Saved {saved} frames to {folder}")