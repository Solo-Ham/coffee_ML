"""
test_field3_c6.5.py -- headless live presence test, C920 c920-v3-field profile,
v4 model, confidence threshold 0.65, 2-of-3 temporal filter.

- Locks c920-v3-field via camera_config.open_camera() (verified on open)
- Adaptive gain via GainController (exposure stays locked at 4 = 0.4 ms)
- Standard crop: 1080x1080 center -> 640x640
- YOLO11n-cls @ imgsz=320, numpy BGR array (no PIL path)
- Per-frame: label = positive only if conf >= 0.65, else negative
- Final decision: PRESENT if >= 2 of last 3 frames positive, else ABSENT
- Nothing written to disk
"""
import sys
import time
from collections import deque

import cv2

from camera_config import GainController, open_camera
from ultralytics import YOLO

MODEL_PATH = sys.argv[1] if len(sys.argv) > 1 else \
    "/home/solo/coffee_ML/runs/coffee_cls_v4/weights/best.pt"
THRESH = float(sys.argv[2]) if len(sys.argv) > 2 else 0.65

model = YOLO(MODEL_PATH)
names = model.names
print(f"Model: {MODEL_PATH}")
print(f"Classes: {names}")
print(f"Confidence threshold: {THRESH}")

cap = open_camera()          # applies + verifies c920-v3-field (1920x1080 MJPG)
ctrl = GainController()      # gain-only adaptive; exposure fixed at 4 (0.4 ms)

for _ in range(10):          # discard stale frames
    cap.read()

history = deque(maxlen=3)
print("Headless presence test (v4 + thresh + 2-of-3). Ctrl+C to stop.")
try:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        ctrl.update(frame, time.time())

        # standard crop: 1080x1080 center -> 640x640
        h, w = frame.shape[:2]
        x1 = (w - h) // 2
        crop = frame[:, x1:x1 + h]
        crop = cv2.resize(crop, (640, 640), interpolation=cv2.INTER_AREA)

        # numpy BGR array directly (avoids PIL path)
        res = model.predict(crop, imgsz=320, verbose=False)[0]
        cls = int(res.probs.top1)
        conf = float(res.probs.top1conf)
        raw_label = names[cls]

        # threshold: only accept positive if confident
        if raw_label == "positive" and conf < THRESH:
            eff_label = "negative"
        else:
            eff_label = raw_label

        history.append(eff_label)
        if len(history) == 3:
            final = "PRESENT" if history.count("positive") >= 2 else "ABSENT"
            print(f"{final}  (raw={raw_label} {conf:.3f}, eff={eff_label}, "
                  f"hist={list(history)})")

        time.sleep(0.5)
except KeyboardInterrupt:
    pass
finally:
    cap.release()