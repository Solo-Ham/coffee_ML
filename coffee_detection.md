Coffee Leaf Presence Detection — Project Document
Task: Binary presence detection of coffee leaf clusters (present/absent), no bounding boxes, no disease grading.
Target: Raspberry Pi 5 (8 GB) on a robot moving at 0.5 m/s (stress-tested faster).
Camera: Logitech C920 HD 1080p, deployed on /dev/video2 (T470 built-in camera is video0/1).
Host used for capture/validation: ThinkPad T470, Ubuntu 24.04, Python 3.14 venv (~/coffee_ML/venv), torch 2.16.0+cpu, torchvision 0.29.2+cpu, ultralytics 8.4.260.
Training host: Kaggle T4 x2 GPU (v1), T470 CPU (v2 fine-tune).

1. Camera Configuration — c920-v3-field
Locked manually via v4l2-ctl on /dev/video2 (C920 control names on this driver differ from generic docs):

Control	Value	Notes
focus_automatic_continuous	0	focus locked
focus_absolute	150	sharp at ~50 cm working distance (range 0–1023)
auto_exposure	1	manual mode (menu 1=Manual)
exposure_time_absolute	4	0.4 ms (unit is 100 µs on this driver)
white_balance_automatic	0	WB locked
white_balance_temperature	6500	range 2800–6500
gain	30 start; adaptive 0–100	camera max is 100 on this driver
brightness/contrast/saturation/sharpness	defaults	
backlight_compensation	0	
power_line_frequency	1 (50 Hz)	
zoom_absolute	min	no digital zoom
pan_absolute, tilt_absolute	0	
Stream format	1920×1080, 30 fps, MJPG, buffersize 1	
Lock command:

bash
v4l2-ctl -d /dev/video2 \
  -c focus_automatic_continuous=0 -c focus_absolute=150 \
  -c auto_exposure=1 -c exposure_time_absolute=4 \
  -c white_balance_automatic=0 -c white_balance_temperature=6500 \
  -c gain=30
  
1.1 Decision rationale
Focus 150: sweep at 50 cm (values 150–400) showed 150–200 sharpest on leaves; 150 chosen for ~50 cm working distance. Lower numbers focus closer on this driver; 80 was sharp at 20 cm.

Exposure 4 (0.4 ms): at 0.5 m/s, blur budget is ~2–3 px; 20 ms gave heavy blur; 4 ms freezes motion even at faster-than-0.5 m/s walking/panning. Motion test (sun04) and faster Day 2 movement showed no smearing.

WB 6500: neutral under forest shade/daylight; lower values made shade cyan; 6500 kept leaf green natural.

Gain adaptive via GainController: fixed exposure means brightness must be held by gain. Controller: target median gray 90, deadband 15, gain 0–100 (camera max), max step 12 per 0.5 s, clip limit 4 %, settle 3 frames, kp 0.3. Behavior observed:

Bright direct sun → gain=0, state at_min, median 128–136, clip 0.0–0.1 % (leaf shape still readable; kept as positives)

Shade → gain 30–69, median 79–81, state ok

Deep shade → gain=100, at_max, median 35–65 (dark but readable; kept as hard positives/negatives)

Why manual everywhere: fswebcam resets V4L2 controls on open and silently ignored focus_absolute; OpenCV VideoCapture does not reset V4L2. Therefore: set controls with v4l2-ctl, read frames with OpenCV.

Why not --set in fswebcam: it only applied some controls (gain printed, focus silently ignored). Dropped fswebcam entirely.

2. Crop Standard — the “game changer”
Every image presented to the model must first be transformed identically:

python
h, w = frame.shape[:2]              # 1080, 1920
x1 = (w - h) // 2                   # 420
crop = frame[:, x1:x1 + h]          # 1080×1080, full height, center square
crop = cv2.resize(crop, (640, 640), interpolation=cv2.INTER_AREA)
Why: an earlier tight 640×640 center slice (1/3 of width) magnified blur/noise ~3× and cut off clusters. Full-height 1080×1080 → 640×640 keeps the whole plant vertically, removes outer 420 px left/right (sky/house clutter), preserves edge clusters during motion, and downscaling averages noise.

Same transform is used in: make_crops.py, training dataset, live test_field.py, and future Pi 5 inference.

Saved as JPEG quality 92 (dataset) / in-memory JPEG q95 (live test, then discarded).

3. Data Collection Sessions
Day	Sessions	Content	Plant stage
Day 1	day1, day1.2…day1.7, sun01(empty), sun03, sun04	coffee clusters, shade/sun/motion; sun04 = motion test in shade	all young plants
Day 2	day2.1–day2.4	coffee in open field, sun patches, trunks, paths; negatives of open ground/weeds	mostly older plants, few young
Day 3	day3.1–day3.6 = hard negatives; day3.7 = upward-facing young coffee (+ motion/weed frames at end)	field errors from Day 2/3 field test	hard cases
Collection method: capture.py with CLI metadata (--garden --session --stage --light --side --dist --height --tilt), saving session.json, ctrls.txt, log.csv (file,time,gain,median,clip_pct,exp_state,sharpness), and JPEGs. Raw frames at 1920×1080, interval 0.4 s, stored under ~/coffee_data/raw/test/<session>/.

4. Data Pipeline (non-destructive)
text
raw/            read-only originals (never modified)
  └─ test/<session>/*.jpg, log.csv, session.json, ctrls.txt
cropped_v2/     make_crops.py  (skips existing → resumable)
selected/       select_dataset.py (dedupe + exposure filter, copies survivors)
dataset/        positive/ negative/ discard/  (symlinks only; selected/ untouched)
train/ val/     symlinks built from dataset/ (train = day1–day1.6, sun03, sun04, day2.1, day2.2, day2.4; val = day1.7 + day2.3)
4.1 Dedupe / filter parameters (select_dataset.py)
imagehash.phash, Hamming threshold 10

MIN_GAP = 5 frames (~2 s at 0.4 s interval)

Log filter: median < 30 or > 160 or clip_pct > 5.0 → dropped

Applied per session

Result: ~13k raw → 3,357 selected (Day1: 1,799; Day2: 1,558). Day 3 later added ~468 selected.

4.2 Selected counts after Day 1 + Day 2 labeling
Overall: positive 2,035, negative 643, discard 718 (sum 3,396 vs selected 3,357 → 39 double-links removed with comm -12 cleanup).

Per session (after labeling):

Session	pos	neg	disc
day1	31	1	8
day1.2	27	4	2
day1.3	65	10	3
day1.4	166	25	28
day1.5	203	15	43
day1.6	244	36	63
day1.7	463	199	151
sun03	8	0	8
sun04	5	0	9
day2.1	292	28	81
day2.2	311	178	135
day2.3	185	95	173
day2.4	35	51	12
4.3 Labeling rules
Positive: identifiable coffee leaf cluster anywhere in the 640×640 crop (even partial at edge) at working distance.

Negative: no identifiable coffee — weeds, straw, soil, trunks, sky, open paths; distant/out-of-focus background green treated as negative.

Discard: ambiguous, camera/hardware obstructions, people, glare, blue chair, dense unreadable clutter. Never trained on.

Labels stored as symlinks via helper loops (ln -sf); reclassify with rm -f on old symlink + ln -sf on new; selected/ never altered.

Contact sheets: montage ... -tile 8x -geometry 240x135+2+2 -set label '%t' -pointsize 11 (80 per sheet, chunks for large sessions).

4.4 Train/val split
Session-held-out validation: val/ = day1.7 (young plants) + day2.3 (older plants) — 646 pos / 291 neg = 937 links, 11 dangling → 926 valid (5 dangling in train → 1,839 valid train of 1,844).

train/ = day1–day1.6, sun03, sun04, day2.1, day2.2, day2.4.

This split was deliberate: validation covers both young and old plants and unseen sessions; no frame overlap (verified with comm -12 → only directory header names matched).

5. Model v1 — Training (Kaggle T4 GPU)
Architecture: YOLOv11n-cls (yolo11n-cls.pt ImageNet-pretrained), 1,528,586 params, 3.2 MB.

Dataset on Kaggle: solomonobonyo/coffee-leaf-presence-dataset (zip 344.29 MB; train/negative 348, train/positive 1,373; val/negative, val/positive) mounted at /kaggle/input/datasets/solomonobonyo/coffee-leaf-presence-dataset.

Command:

bash
yolo classify train \
  data=/kaggle/input/datasets/solomonobonyo/coffee-leaf-presence-dataset \
  model=yolo11n-cls.pt \
  epochs=30 imgsz=320 batch=16 \
  project=/kaggle/working/runs name=coffee_cls_v1 \
  patience=10 workers=2
Result: early-stopped at epoch 15; best epoch 5; final top1_acc = 0.952 (0.9525 local). AMP on; AdamW auto (lr 0.001667). 5.5 min training.

Local T470 validation reproduced 0.9525; CPU inference 12.8 ms/image.

5.1 v1 confusion matrix (926 valid val; rows = predicted, cols = true)
text
                 true neg   true pos
pred neg (0)        269         28
pred pos (1)         16        613
TN 269, FP 16, FN 28, TP 613

top1 0.9525; positive recall 95.6 %; negative recall 94.4 %; precision 97.5 %; F1 96.5 %

Note on orientation: column sums equal the true class totals (285 negatives = 269+16; 641 positives = 28+613), confirming rows = predicted, columns = true.

6. Field Testing v1 (T470 + C920, locked profile)
Script test_field.py: locks c920-v3-field, opens /dev/video2 at 1920×1080 MJPG, discards 10 frames, then headless loop: apply 1080×1080→640×640 crop; pass numpy BGR array directly to model.predict(crop, imgsz=320); print PRESENT/ABSENT (label, conf) every 0.5 s; nothing written to disk.

Important bug avoided: cv2.imencode buffer → model.predict(buf) triggers Ultralytics PIL path (Image.fromarray) → MemoryError on Python 3.14 + PIL 13 even with 5 GB RAM free. Passing the numpy array directly uses OpenCV resize and works.

Results: tiny mango plant misclassified as coffee; other plants correct. In many unseen gardens (bushy, cluttered), >98 % recognition; failures: too-young plants with leaves facing up, and 3 confusing weeds (captured for training). One day the environment was very bushy — still succeeded.

7. Day 3 Hard-Case Collection & Selection
Session	Content	Selected after dedupe	Linked to train
day3.1	broadleaf sapling weed	35	20 negative
day3.2	same weed, older leaves	18	5 negative
day3.3	upward-facing-leaf weed	51	20 negative
day3.4	mango leaves	29	12 negative (bright/mid/dark)
day3.5	mixed weeds (2 types) + jackfruit + mango fruit	54	20 negative (+3 optional mango fruit)
day3.6	jackfruit, curled/hot-weather leaves	40	5 negative
day3.7	upward-leaf young coffee + motion/weed frames at end	241	30 positive
Manual exclusions: people in frame (00110/00115 in day3.1, 00185 in day3.3, 00250 in day3.5, 00465/00831/00841/01161–01186 in day3.7), trunk-only, empty sky/field, blurred.

Train totals after Day 3: positive 1,408 (1,378 + 30), negative 436 (348 + 88); val unchanged 646/291. Ratio 3.23:1 (v1 was 3.96:1). Day 3 = 118 of 1,844 train (6.4 %).

8. Model v2 — Fine-Tune (T470 CPU)
Starting weights: ~/coffee_ML/best.pt (v1).

Command:

bash
yolo classify train \
  data=/home/solo/coffee_data \
  model=/home/solo/coffee_ML/best.pt \
  epochs=10 imgsz=320 batch=16 lr0=0.0005 patience=5 \
  project=/home/solo/coffee_ML/runs name=coffee_cls_v2
Caveat: optimizer=auto ignored lr0=0.0005 and used AdamW lr 0.001667. For v3, pass optimizer=AdamW lr0=0.0003 explicitly if low LR is required.

Runtime: 10 epochs in 0.466 h (~28 min), CPU (0 G GPU), 115 it/epoch, ~1.2 s/it.

Loss: 0.1355 → 0.0418 (steady decline, no divergence).

Val top1 per epoch: 0.888, 0.920, 0.946, 0.925, 0.935, 0.946, 0.951, 0.941, 0.941, 0.957. Final top1_acc = 0.9568; top5 1.0.

Saved: ~/coffee_ML/runs/coffee_cls_v2/weights/best.pt (3.2 MB), last.pt. Backup to ~/coffee_ML/models/v2/coffee_cls_v2_best.pt recommended.

8.1 v2 confusion matrix (926 valid val; rows = predicted, cols = true)
text
                 true neg   true pos
pred neg (0)        256         11
pred pos (1)         29        630
TN 256, FP 29, FN 11, TP 630

top1 0.9568; positive recall 98.3 %; negative recall 89.8 %; precision 95.6 %; F1 96.9 %

8.2 v1 → v2 change
Metric	v1	v2	Δ
top1	0.9525	0.9568	+0.43 %
FP (neg→pos)	16	29	+13
FN (pos→neg)	28	11	−17
Positive recall	95.6 %	98.3 %	+2.7 %
Negative recall	94.4 %	89.8 %	−4.6 %
Precision (pos)	97.5 %	95.6 %	−1.9 %
F1	96.5 %	96.9 %	+0.4 %
Interpretation: v2 became more eager to say positive — it reduced missed coffee (FN 28→11) at the cost of more false positives (FP 16→29). Net accuracy/F1 slightly improved. The 29 FPs (negatives predicted positive) were reviewed: mostly the weed that appears only in day1.7 (never trained on) plus a few familiar plants. The 11 FNs are hard occlusion/shade frames (e.g. day1.7__day1.7_01539.jpg: coffee behind a thick trunk/branches, back-lit) — types that were handled correctly in the live field test.

8.3 Day 3 hard-case checks with v2
Session	Expected	v2 correct
day3.1	negative	35/35
day3.2	negative	18/18
day3.3	negative	51/51
day3.4	negative	26/29 (mango)
day3.5	negative	54/54
day3.6	negative	40/40
day3.7	positive (coffee portion) / negative (motion+weed tail)	155/241 predicted positive; remainder correctly negative
Note: day3.7 contains upward-leaf coffee plus camera-motion negatives (ground/sky/weed flashes) and a coiled-leaf weed tail — the “misses” there are negatives correctly called negative.

9. Error Analysis
v2 FP (29, true negative → predicted positive): dominated by the day1.7-only weed species; a few familiar plants. Because day1.7 is in the held-out val set, the model has never seen that weed in training — a genuine novel weed, not a training flaw.

v2 FN (11, true positive → predicted negative): heavy occlusion/shade frames (day1.7_01539-type). Isolated single frames; at 0.5 m/s the robot sees many adjacent frames per cluster; a 2-of-3 temporal filter on the Pi removes their practical effect.

Mango: 26/29 — structurally closest non-coffee (lanceolate, glossy, strong midrib). Accepted at ~90 % rather than chasing 100 % (risk of overfitting; mango rare in target gardens).

10. Known Limitations
Model is binary only — no localisation (no boxes), no disease/stage grading.

New/unseen weed species can produce FPs until added as hard negatives (e.g. day1.7 weed).

Very tiny upward-facing seedlings and heavily occluded/shaded frames remain the weakest positives; temporal filtering mitigates.

Bright direct sun (at_min, median 128–136) and deep shade (at_max, median 35–65) are readable but at the edges of the sensor range; no profile change made to keep consistency.

5 train + 11 val dangling symlinks from double-link cleanup are ignored automatically (corrupt messages) — harmless.

Fine-tune v2 ignored requested lr0 due to optimizer=auto; specify optimizer explicitly for v3.

Python 3.14 + PIL 13 MemoryError when passing JPEG buffers to Ultralytics — use numpy BGR arrays for inference.

11. Next Steps
Back up v2 (cp runs/coffee_cls_v2/weights/best.pt models/v2/coffee_cls_v2_best.pt).

Day 4 capture of the day1.7-only weed + familiar FP plants (fresh images, same locked profile, raw/test/day4.x). Keep the holdout honest: do not copy val FPs into train; capture new frames instead.

Pipeline for day4: make_crops.py → select_dataset.py → contact sheets → reject people/blur/empty → link modestly: ~15–20 per new weed species, ~5–10 per familiar plant (total ~50–80 negatives).

Fine-tune v3 from v2, short and low-LR:

bash
yolo classify train data=/home/solo/coffee_data \
  model=/home/solo/coffee_ML/runs/coffee_cls_v2/weights/best.pt \
  epochs=5 imgsz=320 batch=16 optimizer=AdamW lr0=0.0003 patience=4 \
  project=/home/solo/coffee_ML/runs name=coffee_cls_v3
Accept v3 if top1 ≥ 95.3 % and FP down; reject if top1 < 94 % or FN > 20.

Pi 5 (when available):

Export INT8 TFLite: yolo export model=.../best.pt format=tflite int8=True imgsz=320 (needs internet, pulls TensorFlow once).

Reuse c920-v3-field lock + 1080×1080→640×640 crop.

Inference loop: numpy array → model → PRESENT/ABSENT; temporal filter 2-of-3 consecutive frames; optional confidence threshold (~0.65) for borderline frames.

Log predictions (timestamp, label, conf) for post-deployment regression.

12. Command Reference
bash
# Crop (resumable)
source ~/coffee_ML/venv/bin/activate
python3 ~/coffee_ML/make_crops.py

# Dedupe + filter
python3 ~/coffee_ML/select_dataset.py

# Contact sheet (80 per sheet, labelled)
cd ~/coffee_data/selected
files=( dayX.Y__*.jpg )
montage "${files[@]:0:80}" -tile 8x -geometry 240x135+2+2 \
  -set label '%t' -pointsize 11 ~/coffee_ML/sheets/dayX.Y_p0.jpg

# Link symlinks (positives/negatives)
ln -sf "$PWD/$f" ~/coffee_data/dataset/positive/$f
ln -sf "$PWD/$f" ~/coffee_data/train/positive/$f
# reclassify: rm -f old symlink, ln -sf new

# Validate
python3 - <<'EOF'
from ultralytics import YOLO
m = YOLO(".../best.pt")
r = m.val(data="/home/solo/coffee_data", imgsz=320, split="val", verbose=False)
print(f"top1={r.top1:.4f}"); print(r.confusion_matrix.matrix)
EOF

# Live field test (headless; in-memory only)
python3 ~/coffee_ML/test_field.py   # numpy BGR crop passed directly; no files written

# Export for Pi 5
yolo export model=.../best.pt format=tflite int8=True imgsz=320
13. File / Path Reference
Item	Path
v1 weights	~/coffee_ML/best.pt
v1 backup	~/coffee_ML/models/v1/coffee_cls_v1_best.pt
v2 weights	~/coffee_ML/runs/coffee_cls_v2/weights/best.pt
v2 backup (planned)	~/coffee_ML/models/v2/coffee_cls_v2_best.pt
Raw captures	~/coffee_data/raw/test/<session>/
Crops	~/coffee_data/cropped_v2/<session>/
Deduped	~/coffee_data/selected/
Labels	~/coffee_data/dataset/{positive,negative,discard}/
Split	~/coffee_data/{train,val}/{positive,negative}/
Scripts	camera_config.py, capture.py, make_crops.py, select_dataset.py, test_field.py
Sheets	~/coffee_ML/sheets/
Kaggle dataset	solomonobonyo/coffee-leaf-presence-dataset
Kaggle notebook	coffee_cls_v1 (T4 x2)
14. Lessons Learned / Decision Log
fswebcam silently ignores many V4L2 controls; use v4l2-ctl + OpenCV.

V4L2 names on this driver: focus_automatic_continuous, auto_exposure, exposure_time_absolute, white_balance_automatic, white_balance_temperature.

Exposure unit is 100 µs → 4 = 0.4 ms, fast enough to freeze motion at >0.5 m/s.

Tight center crops magnify blur and cut clusters; full-height 1080×1080 → 640×640 is the correct standard.

Dedupe with perceptual hash + time gap + exposure log filter is essential for bursty captures (~13k → ~3.3k usable).

Session-held-out validation is the only honest test; random splits leak near-duplicates.

Hard negatives from the same gardens (weeds, trunks, sky, straw) prevent “green = coffee” shortcuts.

Distant/unclear background coffee should be labeled negative; only identifiable working-distance clusters are positive.

Passing numpy arrays (not JPEG buffers) avoids Python 3.14/PIL MemoryError in Ultralytics preprocessing.

optimizer=auto overrides requested lr0; specify optimizer explicitly for controlled fine-tunes.

Precision vs recall trade: v2 chose more positive recall (FN 28→11) at cost of more FP (16→29); net accuracy/F1 up.

Temporal filtering (2-of-3 frames) and a confidence threshold are planned to absorb isolated FNs/FPs on the Pi 5.

That's the complete record. Save it as ~/coffee_ML/PROJECT_DOCUMENT.md when you're back at the computer — it has every parameter, count, confusion matrix (with the correct orientation), command, and path needed to resume, reproduce, or hand over the project.

