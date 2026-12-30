from ultralytics import YOLO
import glob, os

m = YOLO("/home/solo/coffee_ML/runs/coffee_cls_v2/weights/best.pt")
names = m.names

# v2's val is day1.7 (young) + day2.3 (older)
val_pos = sorted(glob.glob("/home/solo/coffee_data/val/positive/*.jpg"))
val_neg = sorted(glob.glob("/home/solo/coffee_data/val/negative/*.jpg"))

fn_list = []   # true positive, predicted negative
fp_list = []   # true negative, predicted positive
tn = tp = 0

for f in val_pos:
    if not os.path.exists(f):   # skip dangling symlinks
        continue
    res = m.predict(f, imgsz=320, verbose=False)[0]
    lbl = names[int(res.probs.top1)]
    conf = float(res.probs.top1conf)
    if lbl == "negative":
        fn_list.append((os.path.basename(f), round(conf, 3)))
    else:
        tp += 1

for f in val_neg:
    if not os.path.exists(f):
        continue
    res = m.predict(f, imgsz=320, verbose=False)[0]
    lbl = names[int(res.probs.top1)]
    conf = float(res.probs.top1conf)
    if lbl == "positive":
        fp_list.append((os.path.basename(f), round(conf, 3)))
    else:
        tn += 1

print(f"TP={tp}  FN={len(fn_list)}  TN={tn}  FP={len(fp_list)}")
print("\n=== FALSE NEGATIVES (coffee called negative) ===")
for name, conf in fn_list:
    print(f"  {name}  pred_conf={conf}")

print("\n=== FALSE POSITIVES (non-coffee called positive) ===")
for name, conf in fp_list:
    print(f"  {name}  pred_conf={conf}")

with open("/home/solo/coffee_ML/v2_fn_fp.txt", "w") as f:
    f.write("FALSE NEGATIVES\n")
    for name, conf in fn_list:
        f.write(f"{name}\t{conf}\n")
    f.write("\nFALSE POSITIVES\n")
    for name, conf in fp_list:
        f.write(f"{name}\t{conf}\n")
print("\nSaved full list to /home/solo/coffee_ML/v2_fn_fp.txt")