Coffee Leaf Presence Detection — Project Document
Task: Binary presence detection of coffee leaf clusters (present/absent). No bounding boxes, no disease grading.
Target: Raspberry Pi 5 (8 GB) on a robot moving at 0.5 m/s (stress-tested faster).
Camera: Logitech C920 HD 1080p on /dev/video2 (T470 built-in camera is video0/1).
Host: ThinkPad T470, Ubuntu 24.04, Python 3.14 venv ~/coffee_ML/venv, torch 2.16.0+cpu, torchvision 0.29.2+cpu, ultralytics 8.4.260.
Training: v1 on Kaggle T4 x2; v2–v5 fine-tuned on T470 CPU.
Last update: 2026-12-30.

1. Camera Profile — c920-v3-field
Locked manually with v4l2-ctl on /dev/video2 (C920 control names on this driver differ from generic docs):

Control	Value	Notes
auto_exposure	1	manual mode
exposure_dynamic_framerate	0	stop silent exposure lengthening
exposure_time_absolute	4	0.4 ms (unit is 100 µs) — fixed throughout, never changed
gain	30 start, then software-adaptive 0–100	camera auto-gain OFF; GainController adjusts via v4l2-ctl
focus_automatic_continuous	0	locked
focus_absolute	150	sharp at ~50 cm working distance (range 0–1023)
white_balance_automatic	0	locked
white_balance_temperature	6500	range 2800–6500
brightness/contrast/saturation/sharpness	camera default (0/26/58/4)	
backlight_compensation	0	
power_line_frequency	1	50 Hz
zoom_absolute	min	no digital zoom
pan_absolute, tilt_absolute	0	
Stream	1920×1080, 30 fps, MJPG, buffersize 1	
Decision rationale
Focus 150: 50 cm sweep (values 150–400) → 150–200 sharpest on leaves; 150 chosen for 50 cm working distance. Values 80 and below were sharp at 20 cm.

Exposure 4 (0.4 ms): at 0.5 m/s the blur budget is ~2–3 px. 20 ms gave heavy blur; 4 ms freezes motion even at faster-than-0.5 m/s panning (tested in sun04 and Day 2/3/4 field captures). Exposure was never changed between training and deployment.

WB 6500: neutral in forest shade/daylight; lower values turned shade cyan.

Gain adaptive via GainController: since exposure is fixed, brightness is held by gain only. Controller: target median 90, deadband 15, gain range 0–100 (camera's real max; dict value 200 is clamped in GainController.__init__), max step 12 per 0.5 s, clip limit 4 %, settle 3 frames, kp 0.3. Drops top 20 % (sky) before computing median/clip.

Bright sun → gain 0 (at_min), median 128–136, clip ~0.0 %

Shade → gain 30–69 (ok), median 79–81

Deep shade → gain 100 (at_max), median 35–65 (readable; kept as hard positives/negatives)

Why manual everywhere: fswebcam resets V4L2 controls on open and silently ignored focus_absolute; OpenCV VideoCapture does not reset V4L2. Therefore: v4l2-ctl sets controls; OpenCV reads frames.

camera_config.open_camera() applies the profile, streams, then re-applies and verifies again (some units reset controls once streaming starts). It raises on any mismatch.

2. Crop Standard
Every image presented to the model is transformed identically:

python
h, w = frame.shape[:2]              # 1080, 1920
x1 = (w - h) // 2                   # 420
crop = frame[:, x1:x1 + h]          # 1080×1080, full height, centre square
crop = cv2.resize(crop, (640, 640), interpolation=cv2.INTER_AREA)
Earlier tight 640×640 slices magnified blur/noise ~3× and cut clusters. Full-height 1080×1080 → 640×640 preserves the whole plant vertically, removes 420 px each side (sky/house clutter), preserves edge clusters during motion, and averages noise on downscale.

Applied identically in make_crops.py, training dataset, live field test, and future Pi 5 inference.

Dataset JPEG quality 92; live test uses numpy BGR array directly (no imencode/PIL path).

3. Data Collection Sessions
Day	Sessions	Content	Plant stage
Day 1	day1, day1.2–day1.7, sun03, sun04 (sun01 empty)	coffee clusters, shade/sun/motion; sun04 motion test in shade	all young
Day 2	day2.1–day2.4	open-field coffee, sun patches, trunks, paths, open ground/weeds	mostly older, a few young
Day 3	day3.1–day3.6 hard negatives; day3.7 upward-facing young coffee + motion/weed tail	field failures from Day 2/3 test	hard cases
Day 4	day4.1–day4.9	weed species that caused FPs in the field (pinnate look-alike, upright shrub, wall-side vine, tall slender weed, tall red-stem weed) + person frames	hard negatives
Capture via capture.py with CLI metadata; writes session.json, ctrls.txt, log.csv (file,time,garden,stage,light,weather,side,view,dist_m,height_m,tilt_deg,rowgap_m,profile,gain,median,clip_pct,exp_state,sharpness), 1920×1080 JPEG q95, 0.4 s interval, into ~/coffee_data/raw/test/<session>/.

4. Data Pipeline (non-destructive)
text
raw/            read-only originals
  └─ test/<session>/*.jpg, log.csv, session.json, ctrls.txt
cropped_v2/     make_crops.py (resumable; skips existing)
selected/       select_dataset.py (dedupe + exposure filter; copies survivors)
dataset/        positive/ negative/ discard/  (symlinks only; selected/ untouched)
train/ val/     symlinks built from dataset/ (val = day1.7 + day2.3 only)
4.1 Dedupe / filter (select_dataset.py)
imagehash.phash, Hamming threshold 10

MIN_GAP = 5 frames (~2 s at 0.4 s interval)

Log filter: median < 30 or > 160 or clip_pct > 5.0 → dropped

Applied per session

Day 1 + Day 2: ~13k raw → 3,357 selected (Day1 1,799; Day2 1,558)

4.2 Labeling rules
Positive: identifiable coffee leaf cluster anywhere in the 640×640 crop (even partial at edge) at working distance.

Negative: no identifiable coffee — weeds, straw, soil, trunks, sky, open paths; distant/out-of-focus background green treated as negative.

Discard: ambiguous, camera/hardware obstructions, people, glare, blue chair, unreadable clutter. Never trained on.

Labels stored as symlinks (ln -sf); reclassify with rm -f old symlink + ln -sf new; selected/ never altered.

4.3 Train/val split
val/ = day1.7 (young) + day2.3 (older) — session-held-out; honest unseen-session validation.

train/ = day1–day1.6, sun03, sun04, day2.1, day2.2, day2.4, day3., day4..

day4.7 and day4.8 deliberately kept unseen (small second test set).

11 dangling symlinks in val and 5 in train are ignored automatically (double-link cleanup artefacts).

4.4 Label corrections applied
5 frames in val/negative were found to contain coffee traces → moved to val/positive (legitimate ground-truth fix). Val went from 926 valid → 921 valid after corruption skips; totals adjusted accordingly.

5. Model Progression (v1 → v5)
All: YOLOv11n-cls, 1,528,586 params, 3.2 MB, imgsz=320, batch=16.

Model	Train	Val	top1	TN	FP	FN	TP	Best epoch	Notes
v1	1,726	926	0.9525	269	16	28	613	5	Kaggle T4, 30 ep, early stop 15
v2	1,844	926	0.9568	256	29	11	630	10	+day3 (30 pos, 88 neg)
v3	1,909	926	0.9546	254	29	11	630	4	+day4.1/4.2 (52 neg)
v4	1,940	926→921	0.9631	258	22	12	629	4	+day4.3/4.4/4.5 + label fix
v5	1,986	921	0.9631	260	20	14	627	4	+day4.5/4.6/4.9 (46 neg)
Training commands
v1 (Kaggle T4):

text
yolo classify train data=/kaggle/input/datasets/solomonobonyo/coffee-leaf-presence-dataset \
  model=yolo11n-cls.pt epochs=30 imgsz=320 batch=16 name=coffee_cls_v1 patience=10 workers=2
v2 (T470 CPU) — note optimizer=auto overrode lr0:

text
yolo classify train data=~/coffee_data model=~/coffee_ML/best.pt \
  epochs=10 imgsz=320 batch=16 lr0=0.0005 patience=5 name=coffee_cls_v2
v3–v5 (T470 CPU):

text
yolo classify train data=~/coffee_data model=~/coffee_ML/runs/coffee_cls_v<N-1>/weights/best.pt \
  epochs=5 imgsz=320 batch=16 optimizer=AdamW lr0=0.0003 patience=4 name=coffee_cls_v<N>
v5 final matrix (rows = predicted, cols = true)
text
                 true neg   true pos
pred neg (0)        260         14
pred pos (1)         20        627
top1 = 0.9631; positive recall 97.8 %; negative recall 92.9 %; precision 96.9 %; F1 ≈ 97.4 %.

Speed: 14.3 ms/image on T470 CPU.

Hard-case behaviour (v4 → v5)
Session	v4	v5
day4.5 (tall slender weed)	103/106 (97.2%)	103/106 (97.2%)
day4.6	37/43 (86.0%)	37/43 (86.0%)
day4.9 (red-stem weed)	39/43 (90.7%)	43/43 (100%)
day4.7 (unseen)	15/15 (100%)	15/15 (100%)
day4.8 (unseen)	36/36 (100%)	36/36 (100%)
v5 fixes day4.9 to 100 % with no regression on other sessions or unseen day4.7/4.8.

6. Field Testing
6.1 First field test (v1, untouched rows and unseen gardens)
Headless test: lock profile → 1080×1080→640×640 crop → numpy BGR array → model.predict(crop, imgsz=320); print PRESENT/ABSENT + confidence every 0.5 s; nothing written to disk.

Important bug avoided: passing cv2.imencode JPEG buffers to Ultralytics triggers the PIL path (Image.fromarray) → MemoryError on Python 3.14 + PIL 13 even with 5 GB RAM free. Passing numpy BGR arrays uses OpenCV resize and works.

Result: >98 % recognition across unseen gardens and untouched rows. Failures: tiny upward-facing young coffee, 3 confusing weeds, one small mango plant.

Environment was described as bushy and cluttered — still succeeded.

6.2 Hard-negative capture rounds
Day 3: captured upward-leaf young coffee (day3.7) and the weeds/mango/jackfruit that caused FPs (day3.1–3.6). v2 fine-tuned.

Day 4: captured the weed species that caused remaining FPs across day4.1–4.9 (pinnate look-alike, upright shrub, wall-side vine, tall slender weed, tall red-stem weed) plus person frames. v3–v5 fine-tuned progressively.

day4.9 (tall red-stem yellowing-leaf weed) was the failed-case species captured fresh — v5 brought it to 100 % negative.

6.3 Live test script with threshold + temporal filter (test_field3_c6.5.py)
Locks c920-v3-field via camera_config.open_camera() (verified on open)

Adaptive gain via GainController (exposure fixed at 4 = 0.4 ms)

Standard crop: 1080×1080 centre → 640×640

YOLO11n-cls @ imgsz=320, numpy BGR array

Confidence threshold 0.65: positive only if conf ≥ 0.65, else effective negative

2-of-3 temporal filter: final PRESENT if ≥2 of last 3 frames are positive

Nothing written to disk

Usage:

text
python3 ~/coffee_ML/test_field3_c6.5.py [model.pt] [threshold]
# default: ~/coffee_ML/runs/coffee_cls_v5/weights/best.pt, 0.65
Live v4/v5 test with threshold + filter: only two weed species still caused occasional PRESENT (one of them already in day4 data — now fixed in v5; the other captured fresh as day4.9 and fixed in v5).

Remaining noise was described as occasional single-frame — absorbed by the 2-of-3 filter.

6.4 Camera drop incident
C920 fell ~30 cm; re-verified with camera_config.py (profile applied and verified) and a sharp-frame check — focus 150 still sharp, no profile change needed.

7. Error Analysis
v1 FP=16 — mostly the day1.7-only weed + a few hard negatives; FN=28 dominated by upward-leaf young coffee.

v2 — fixed upward-leaf coffee (FN 28→11) at the cost of more FP (16→29) — the known precision/recall trade.

v3 — same holdout (day1.7 weed untouchable, it's held out); day4.1/4.2 field FPs improved.

v4 — day4.3–4.5 shaded look-alikes; FP 29→22, top1 →0.9631 after label fix.

v5 — day4.5/4.6/4.9; FP 22→20, day4.9 100 %, no regression on unseen day4.7/4.8.

Remaining 20 FP (v5) are dominated by the day1.7-only weed in its hardest shaded/occluded manifestation — a documented unseen-weed limitation, mitigated in deployment by confidence threshold (0.65) and 2-of-3 temporal filter.

Remaining 14 FN are hard occlusion/shade frames (e.g. coffee behind a trunk, back-lit leaves). Single-frame misses; temporal filter handles them.

Mango: ~90 % negative correct — accepted; structurally closest non-coffee (lanceolate, glossy, strong midrib). Not chased to 100 % to avoid overfitting.

5 mislabeled val negatives (containing coffee traces) corrected → val totals changed to 651 pos / 286 neg-linked (921 valid after corruption skips).

8. Known Limitations
Binary only — no localisation (no bounding boxes), no disease/stage grading.

New/unseen weed species can produce FPs until captured and fine-tuned (day1.7-only weed is the current example).

Very tiny upward-facing seedlings and heavily occluded/shaded frames remain the weakest positives; temporal filtering mitigates.

Bright direct sun (at_min, median 128–136) and deep shade (at_max, median 35–65) are readable but at the sensor's dynamic extremes; no profile change made to preserve consistency.

5 train + 11 val dangling symlinks from double-link cleanup are ignored automatically (corrupt messages) — harmless.

optimizer=auto in v2 overrode requested lr0; v3–v5 explicitly set optimizer=AdamW lr0=0.0003.

Python 3.14 + PIL 13 MemoryError when passing JPEG buffers to Ultralytics — use numpy BGR arrays for inference.

c920-v3-field gain dict value 200 is clamped to camera max 100 by GainController.__init__.

9. Current State and Next Steps
Current deployment candidate: v5
Weights: ~/coffee_ML/runs/coffee_cls_v5/weights/best.pt (~3.2 MB)

Backup: ~/coffee_ML/models/v5/coffee_cls_v5_best.pt (create if not yet)

Holdout: top1 = 0.9631, FP 20, FN 14, positive recall 97.8 %, negative recall 92.9 %

Hard cases: day4.9 100 %, unseen day4.7/4.8 100 %, day4.5 97.2 %, day4.6 86 %

Field behaviour: two weed species previously causing noise — both now in training; threshold 0.65 + 2-of-3 filter suppressed residual single-frame glitches

Next steps
Back up v5 (cp runs/coffee_cls_v5/weights/best.pt models/v5/coffee_cls_v5_best.pt).

Field test v5 with test_field3_c6.5.py — target: zero persistent FPs on the previously failing weeds; coffee PRESENT stable; single-frame glitches filtered.

Export INT8 TFLite for Pi 5 (needs internet; downloads TensorFlow once):

text
yolo export model=~/coffee_ML/models/v5/coffee_cls_v5_best.pt format=tflite int8=True imgsz=320
Pi 5 deployment:

reuse camera_config.py (c920-v3-field) — verified apply-and-readback

same 1080×1080 → 640×640 crop

threshold 0.65 on PRESENT

2-of-3 temporal filter (or hysteresis: enter at high threshold, exit at low)

log every prediction (timestamp, label, confidence) for post-deployment regression

keep day4.7/day4.8 (33 frames) as unseen regression set

If new field failures appear — capture fresh negatives in the exact condition, run the same make_crops.py → select_dataset.py → contact sheet → link → short fine-tune pipeline (v6), then re-validate on the same val and unseen day4.7/4.8.

10. Command Reference
bash
# Crop new sessions (resumable; reads raw/test, writes cropped_v2)
source ~/coffee_ML/venv/bin/activate
python3 ~/coffee_ML/make_crops.py

# Dedupe + exposure filter → selected/
python3 ~/coffee_ML/select_dataset.py

# Contact sheets (80 per sheet, labelled)
cd ~/coffee_data/selected
files=( dayX.Y__*.jpg )
montage "${files[@]:0:80}" -tile 8x -geometry 240x135+2+2 \
  -set label '%t' -pointsize 11 ~/coffee_ML/sheets/dayX.Y_p0.jpg

# Link negatives into train (val untouched)
cd ~/coffee_data/selected
for n in <numbers>; do
  f="dayX.Y__dayX.Y_${n}.jpg"; [ -e "$f" ] || continue
  ln -sf "$PWD/$f" ~/coffee_data/dataset/negative/$f
  ln -sf "$PWD/$f" ~/coffee_data/train/negative/$f
done

# Reclassify / move symlinks
f="dayX.Y__dayX.Y_NNNNN.jpg"
rm -f ~/coffee_data/dataset/negative/$f
ln -sf ~/coffee_data/selected/$f ~/coffee_data/dataset/positive/$f

# Validate
python3 - <<'EOF'
from ultralytics import YOLO
m = YOLO(".../best.pt")
r = m.val(data="/home/solo/coffee_data", imgsz=320, split="val", verbose=False)
print(f"top1={r.top1:.4f}"); print(r.confusion_matrix.matrix)
EOF

# Per-session negative-correct check
python3 - <<'EOF'
from ultralytics import YOLO
import glob
m = YOLO(".../best.pt"); names = m.names
for s in ["day4.5","day4.6","day4.9","day4.7","day4.8"]:
    files = sorted(glob.glob(f"/home/solo/coffee_data/selected/{s}__*.jpg"))
    if not files: continue
    correct = sum(1 for f in files
                  if names[int(m.predict(f, imgsz=320, verbose=False)[0].probs.top1)] == "negative")
    print(f"  {s} → {correct}/{len(files)}")
EOF

# Fine-tune from previous version
yolo classify train data=~/coffee_data \
  model=~/coffee_ML/runs/coffee_cls_v<N-1>/weights/best.pt \
  epochs=5 imgsz=320 batch=16 optimizer=AdamW lr0=0.0003 patience=4 \
  project=~/coffee_ML/runs name=coffee_cls_v<N>

# Live field test (threshold + 2-of-3)
python3 ~/coffee_ML/test_field3_c6.5.py /path/to/best.pt 0.65

# Export for Pi 5
yolo export model=~/coffee_ML/models/v5/coffee_cls_v5_best.pt format=tflite int8=True imgsz=320
11. File / Path Reference
Item	Path
v1 weights	~/coffee_ML/best.pt
v2 weights	~/coffee_ML/runs/coffee_cls_v2/weights/best.pt
v3 weights	~/coffee_ML/runs/coffee_cls_v3/weights/best.pt
v4 weights	~/coffee_ML/runs/coffee_cls_v4/weights/best.pt
v5 weights (deployment)	~/coffee_ML/runs/coffee_cls_v5/weights/best.pt
v5 backup (to create)	~/coffee_ML/models/v5/coffee_cls_v5_best.pt
Raw captures	~/coffee_data/raw/test/<session>/
Crops	~/coffee_data/cropped_v2/<session>/
Deduped	~/coffee_data/selected/
Labels	~/coffee_data/dataset/{positive,negative,discard}/
Split	~/coffee_data/{train,val}/{positive,negative}/
Scripts	camera_config.py, capture.py, make_crops.py, select_dataset.py, test_field.py, test_field3_c6.5.py
Sheets	~/coffee_ML/sheets/
Kaggle dataset	solomonobonyo/coffee-leaf-presence-dataset
Kaggle notebook (v1)	coffee_cls_v1 (T4 x2)
Project document	~/coffee_ML/PROJECT_DOCUMENT.md
12. Lessons Learned / Decision Log
fswebcam silently ignores many V4L2 controls; use v4l2-ctl + OpenCV.

V4L2 names on this driver: focus_automatic_continuous, auto_exposure, exposure_time_absolute, white_balance_automatic, white_balance_temperature.

Exposure unit is 100 µs → 4 = 0.4 ms; freezes motion at >0.5 m/s.

Tight centre crops magnify blur and cut clusters; full-height 1080×1080 → 640×640 is the correct standard.

Dedupe with perceptual hash + time gap + exposure log filter is essential for bursty captures (~13k → ~3.3k usable).

Session-held-out validation is the only honest test; random splits leak near-duplicates.

Hard negatives from the same gardens (weeds, trunks, sky, straw) prevent "green = coffee" shortcuts.

Distant/unclear background coffee should be labelled negative; only identifiable working-distance clusters are positive.

Passing numpy arrays (not JPEG buffers) avoids Python 3.14/PIL MemoryError in Ultralytics preprocessing.

optimizer=auto overrides requested lr0; specify optimizer=AdamW explicitly for controlled fine-tunes.

Precision/recall trade: v2 favoured recall; v4/v5 progressively favoured precision. v5 (FP 20, FN 14) is the best-balanced deployment candidate.

Temporal filtering (2-of-3 frames) + confidence threshold (0.65) absorb isolated FNs/FPs and are part of the deployment plan.

Label corrections in val (5 frames with coffee traces) were made before v5; val totals changed accordingly.

