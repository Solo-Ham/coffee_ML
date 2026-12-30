import subprocess, cv2

DEV = "/dev/video2"

def lock(focus, exposure, gain):
    subprocess.run([
        "v4l2-ctl", "-d", DEV,
        "-c", "focus_automatic_continuous=0",
        "-c", f"focus_absolute={focus}",
        "-c", "auto_exposure=1",
        "-c", f"exposure_time_absolute={exposure}",
        "-c", "white_balance_automatic=0",
        "-c", "white_balance_temperature=5000",
        "-c", f"gain={gain}",
    ], check=True)

cap = cv2.VideoCapture(DEV, cv2.CAP_V4L2)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
assert cap.isOpened(), "camera did not open"

# Focus sweep
for f in [100, 200, 300, 400, 500]:
    lock(f, 20, 60)
    for _ in range(10):
        cap.read()
    ret, frame = cap.read()
    if ret:
        cv2.imwrite(f"/home/solo/coffee_ML/focus_{f}.jpg", frame)

cap.release()
print("done — images in ~/coffee_ML/")