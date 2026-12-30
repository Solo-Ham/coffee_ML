"""
test_field_v4.py -- headless live presence test with C920 (c920-v3-field) + v4 model.

Usage:
  python3 test_field_v4.py                          # default: v4
  python3 test_field_v4.py /path/to/best.pt         # override
  python3 test_field_v4.py | tee ~/coffee_ML/test_v4_$(date +%Y%m%d_%H%M).log

Per frame: lock profile via camera_config.open_camera(), adaptive gain via
GainController, standard crop 1080x1080 center -> 640x640, YOLO11n-cls @ 320,
prints PRESENT/ABSENT + confidence, nothing written to disk.
"""
import sys
import time

import cv2

from camera_config import GainController, open_camera
from ultralytics import YOLO

MODEL_PATH = sys.argv[1] if len(sys.argv) > 1 else \
    "/home/solo/coffee_ML/runs/coffee_cls_v4/weights/best.pt"

model = YOLO(MODEL_PATH)
names = model.names
print(f"Model: {MODEL_PATH}")
print(f"Classes: {names}")

cap = open_camera()          # applies + verifies c920-v3-field; 1920x1080 MJPG, buf 1
ctrl = GainController()      # gain-only adaptive; exposure stays 4 (0.4 ms)

for _ in range(10):          # discard stale frames
    cap.read()

print("Headless presence test (v4). Ctrl+C to stop.")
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

        # numpy BGR array directly (avoids PIL path MemoryError)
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