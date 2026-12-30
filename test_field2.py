"""
test_field.py -- headless live presence test with the C920 (c920-v3-field).

Usage:
  python3 test_field.py                                   # default: v2
  python3 test_field.py /home/solo/coffee_ML/best.pt      # test v1 instead
  python3 test_field.py path/to/best.pt | tee test.log    # also save log

Flow per frame:
  lock profile via camera_config.open_camera()  ->  1080x1080 center -> 640x640  ->  YOLO11n-cls (imgsz=320)
  prints PRESENT/ABSENT with confidence; nothing written to disk.
"""
import sys
import time

import cv2

from camera_config import GainController, open_camera   # single source of truth
from ultralytics import YOLO

MODEL_PATH = sys.argv[1] if len(sys.argv) > 1 else \
    "/home/solo/coffee_ML/runs/coffee_cls_v2/weights/best.pt"

model = YOLO(MODEL_PATH)
names = model.names
print(f"Model: {MODEL_PATH}")
print(f"Classes: {names}")

cap = open_camera()          # applies + verifies c920-v3-field, 1920x1080 MJPG, bufsize 1
ctrl = GainController()      # adaptive gain (exposure stays locked at 4 = 0.4 ms)

for _ in range(10):          # discard stale frames
    cap.read()

print("Headless presence test. Ctrl+C to stop.")
try:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        ctrl.update(frame, time.time())          # same gain logic as capture.py

        # standard crop: 1080x1080 center -> 640x640
        h, w = frame.shape[:2]
        x1 = (w - h) // 2
        crop = frame[:, x1:x1 + h]
        crop = cv2.resize(crop, (640, 640), interpolation=cv2.INTER_AREA)

        # pass the numpy BGR array directly (avoids the PIL MemoryError path)
        res = model.predict(crop, imgsz=320, verbose=False)[0]
        cls = int(res.probs.top1)
        conf = float(res.probs.top1conf)
        label = names[cls]

        print(("PRESENT" if label == "positive" else "ABSENT"),
              f"({label}, {conf:.3f})")
        time.sleep(0.5)
except KeyboardInterrupt:
    pass
finally:
    cap.release()