import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
from PIL import Image

BASE = Path(__file__).resolve().parent.parent
ROOT = BASE / "Data"
OUT = BASE / "dataset"
CSV_PATH = BASE / "CSV_Files" / "labels.csv"
EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
SPLITS = {"train": 0.70, "val": 0.15, "test": 0.15}
random.seed(0)

df = pd.read_csv(CSV_PATH).rename(columns={"class": "label"})
df["key"] = df["filename"].apply(lambda p: Path(p).stem)
classes = sorted(df["label"].unique())
class_id = {c: i for i, c in enumerate(classes)}
boxes = {k: g for k, g in df.groupby("key")}

# 1. Pool every image from every folder, ignoring the old splits
images = []
for group in ("Signs", "StopLights"):
    for p in (ROOT / group).rglob("*"):
        if p.suffix.lower() in EXTS:
            images.append((group, p))

# 2. Give each image a "primary class" = the rarest class it contains
freq = df["label"].value_counts().to_dict()
buckets = defaultdict(list)
for group, p in images:
    if p.stem in boxes:
        primary = min(boxes[p.stem]["label"], key=lambda c: freq[c])
    else:
        primary = "_background"
    buckets[primary].append((group, p))

# 3. Shuffle and split each bucket 70/15/15
assignment = {"train": [], "val": [], "test": []}
for primary, items in buckets.items():
    random.shuffle(items)
    n = len(items)
    n_val = max(1, round(n * SPLITS["val"])) if n >= 3 else 0
    n_test = max(1, round(n * SPLITS["test"])) if n >= 3 else 0
    assignment["val"] += items[:n_val]
    assignment["test"] += items[n_val:n_val + n_test]
    assignment["train"] += items[n_val + n_test:]

# 4. Write images and labels
if OUT.exists():
    shutil.rmtree(OUT)
for split, items in assignment.items():
    (OUT / "images" / split).mkdir(parents=True)
    (OUT / "labels" / split).mkdir(parents=True)
    for group, p in items:
        new_name = f"{group}_{p.name}"
        with Image.open(p) as im:
            w, h = im.size
        lines = []
        for r in boxes.get(p.stem, pd.DataFrame()).itertuples():
            xc = (r.xmin + r.xmax) / 2 / w
            yc = (r.ymin + r.ymax) / 2 / h
            bw = (r.xmax - r.xmin) / w
            bh = (r.ymax - r.ymin) / h
            lines.append(f"{class_id[r.label]} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
        shutil.copy(p, OUT / "images" / split / new_name)
        (OUT / "labels" / split / f"{Path(new_name).stem}.txt").write_text("\n".join(lines))

names = "\n".join(f"  {i}: {c}" for c, i in class_id.items())
(OUT / "data.yaml").write_text(
    f"train: images/train\nval: images/val\ntest: images/test\nnames:\n{names}\n"
)

# 5. Report instances per class per split
for split in assignment:
    c = Counter()
    for f in (OUT / "labels" / split).glob("*.txt"):
        for line in f.read_text().splitlines():
            if line.strip():
                c[int(line.split()[0])] += 1
    print(f"\n{split}: {len(assignment[split])} images")
    for name, i in class_id.items():
        print(f"  {i:>2} {name:<26} {c.get(i, 0)}")