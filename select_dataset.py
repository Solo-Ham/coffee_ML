import os, csv, glob, shutil
from PIL import Image
import imagehash

CROP_ROOT = os.path.expanduser("~/coffee_data/cropped_v2")
RAW_ROOT  = os.path.expanduser("~/coffee_data/raw/test")
OUT       = os.path.expanduser("~/coffee_data/selected")

HASH_THRESH = 10
MIN_GAP     = 5
MIN_MEDIAN  = 30
MAX_MEDIAN  = 160
MAX_CLIP    = 5.0

os.makedirs(OUT, exist_ok=True)
kept = drop_dup = drop_log = 0

for session in sorted(os.listdir(CROP_ROOT)):
    cdir = os.path.join(CROP_ROOT, session)
    if not os.path.isdir(cdir):
        continue

    log_path = os.path.join(RAW_ROOT, session, "log.csv")
    meta = {}
    if os.path.exists(log_path):
        with open(log_path) as f:
            for row in csv.DictReader(f):
                meta[row["file"]] = row

    files = sorted(glob.glob(os.path.join(cdir, "*.jpg")))
    prev_h = None
    last_kept = -MIN_GAP

    for i, f in enumerate(files):
        base = os.path.basename(f)
        m = meta.get(base)

        if m:
            try:
                med = float(m.get("median", 100))
                clip = float(m.get("clip_pct", 0))
            except ValueError:
                med, clip = 100, 0
            if med < MIN_MEDIAN or med > MAX_MEDIAN or clip > MAX_CLIP:
                drop_log += 1
                continue

        if i - last_kept < MIN_GAP:
            drop_dup += 1
            continue

        try:
            h = imagehash.phash(Image.open(f))
        except Exception:
            continue
        if prev_h is not None and (h - prev_h) <= HASH_THRESH:
            drop_dup += 1
            continue

        prev_h = h
        last_kept = i
        shutil.copy2(f, os.path.join(OUT, f"{session}__{base}"))
        kept += 1

    print(f"{session}: kept={kept} drop_dup={drop_dup} drop_log={drop_log}")

print(f"FINISHED kept={kept} drop_dup={drop_dup} drop_log={drop_log}")