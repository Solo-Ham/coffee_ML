import cv2, subprocess, time
from ultralytics import YOLO

DEV = "/dev/video2"

subprocess.run([
    "v4l2-ctl", "-d", DEV,
    "-c", "focus_automatic_continuous=0", "-c", "focus_absolute=150",
    "-c", "auto_exposure=1", "-c", "exposure_time_absolute=4",
    "-c", "white_balance_automatic=0", "-c", "white_balance_temperature=6500",
    "-c", "gain=30",
], check=True)

cap = cv2.VideoCapture(DEV, cv2.CAP_V4L2)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

model = YOLO("/home/solo/coffee_ML/best.pt")
names = model.names

for _ in range(10):
    cap.read()

print("Headless presence test. Ctrl+C to stop.")
try:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        h, w = frame.shape[:2]
        x1 = (w - h) // 2
        crop = frame[:, x1:x1 + h]                       # 1080x1080
        crop = cv2.resize(crop, (640, 640), interpolation=cv2.INTER_AREA)

        # Pass the numpy BGR array directly — NO imencode, NO PIL path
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