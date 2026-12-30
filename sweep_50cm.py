import subprocess, cv2

DEV = "/dev/video2"
OUT = "/home/solo/coffee_ML"

def lock(focus, exposure=4, gain=30):
    subprocess.run([
        "v4l2-ctl", "-d", DEV,
        "-c", "focus_automatic_continuous=0",
        "-c", f"focus_absolute={focus}",
        "-c", "auto_exposure=1",
        "-c", f"exposure_time_absolute={exposure}",
        "-c", "white_balance_automatic=0",
        "-c", "white_balance_temperature=6500",
        "-c", f"gain={gain}",
    ], check=True)

cap = cv2.VideoCapture(DEV, cv2.CAP_V4L2)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
assert cap.isOpened(), "camera did not open"

for f in [150, 200, 250, 300, 350, 400]:
    lock(f)
    for _ in range(10):
        cap.read()
    ret, frame = cap.read()
    if ret:
        cv2.imwrite(f"{OUT}/f50_{f}.jpg", frame)
        print(f"wrote f50_{f}.jpg")

cap.release()