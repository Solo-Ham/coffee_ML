"""
prepare_daily.py -- Filter blur/glare, deduplicate bursts, and crop 1920x1080 -> 640x640.
Usage:
  python3 prepare_daily.py --raw ~/coffee_data/raw/garden01 --out ~/coffee_data/cropped/garden01
"""
import argparse
import csv
import os
import shutil
import cv2
import numpy as np

def dhash(image, hash_size=8):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (hash_size + 1, hash_size))
    diff = resized[:, 1:] > resized[:, :-1]
    return sum([2 ** i for (i, v) in enumerate(diff.flatten()) if v])

def hamming_dist(h1, h2):
    return bin(h1 ^ h2).count("1")

def center_crop(img, size=640):
    h, w = img.shape[:2]
    x1 = max(0, (w - size) // 2)
    y1 = max(0, (h - size) // 2)
    return img[y1:y1 + size, x1:x1 + size]

def process_session(session_dir, out_dir, min_sharpness=45.0, max_clip=6.0, hash_thresh=6):
    log_path = os.path.join(session_dir, "log.csv")
    if not os.path.exists(log_path):
        return 0, 0

    os.makedirs(out_dir, exist_ok=True)
    kept, skipped = 0, 0
    last_hash = None

    with open(log_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            fname = row["file"]
            img_path = os.path.join(session_dir, fname)
            if not os.path.exists(img_path):
                continue

            # 1. Quality gate from your capture.py telemetry
            sharp = float(row.get("sharpness", 100.0))
            clip = float(row.get("clip_pct", 0.0))
            if sharp < min_sharpness or clip > max_clip:
                skipped += 1
                continue

            img = cv2.imread(img_path)
            if img is None:
                skipped += 1
                continue

            # 2. Slice exact 640x640 center ROI
            crop = center_crop(img, 640)

            # 3. Deduplicate stationary/slow burst frames on the cropped ROI
            h = dhash(crop)
            if last_hash is not None and hamming_dist(h, last_hash) <= hash_thresh:
                skipped += 1
                continue

            last_hash = h
            cv2.imwrite(os.path.join(out_dir, fname), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
            kept += 1

    return kept, skipped

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--raw", required=True, help="Path to garden or session raw folder")
    p.add_argument("--out", required=True, help="Output folder for clean 640x640 crops")
    p.add_argument("--min-sharp", type=float, default=45.0, help="Min Laplacian variance")
    p.add_argument("--hash-thresh", type=int, default=6, help="Max dHash distance for duplicates (0-64)")
    a = p.parse_args()

    total_kept, total_skipped = 0, 0
    # Supports passing either a single session folder or a parent garden folder
    if os.path.exists(os.path.join(a.raw, "log.csv")):
        sessions = [a.raw]
    else:
        sessions = [os.path.join(a.raw, d) for d in sorted(os.listdir(a.raw))
                    if os.path.isdir(os.path.join(a.raw, d))]

    for s in sessions:
        k, sk = process_session(s, a.out, min_sharpness=a.min_sharp, hash_thresh=a.hash_thresh)
        print(f"[{os.path.basename(s)}] kept={k}  skipped={sk}")
        total_kept += k
        total_skipped += sk

    print(f"\nDONE -> Total clean 640x640 images ready: {total_kept} (filtered {total_skipped})")
