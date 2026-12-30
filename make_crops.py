import os, glob, cv2

RAW_ROOT = os.path.expanduser("~/coffee_data/raw/test")   # adjust if sessions are directly under raw/
OUT_ROOT = os.path.expanduser("~/coffee_data/cropped_v2")
SIZE = (640, 640)

os.makedirs(OUT_ROOT, exist_ok=True)
done = skipped = failed = 0

for session in sorted(os.listdir(RAW_ROOT)):
    sdir = os.path.join(RAW_ROOT, session)
    if not os.path.isdir(sdir):
        continue
    odir = os.path.join(OUT_ROOT, session)
    os.makedirs(odir, exist_ok=True)

    for f in sorted(glob.glob(os.path.join(sdir, "*.jpg"))):
        out_path = os.path.join(odir, os.path.basename(f))
        if os.path.exists(out_path):
            skipped += 1
            continue
        img = cv2.imread(f)
        if img is None:
            failed += 1
            continue
        h, w = img.shape[:2]          # 1080 x 1920
        x1 = (w - h) // 2             # 420
        crop = img[:, x1:x1 + h]      # 1080 x 1080, full height
        crop = cv2.resize(crop, SIZE, interpolation=cv2.INTER_AREA)
        if cv2.imwrite(out_path, crop, [cv2.IMWRITE_JPEG_QUALITY, 92]):
            done += 1
        else:
            failed += 1

    print(f"{session}: done so far={done} skipped={skipped} failed={failed}")

print(f"FINISHED done={done} skipped={skipped} failed={failed}")