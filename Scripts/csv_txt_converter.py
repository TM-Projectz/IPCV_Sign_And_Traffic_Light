import shutil
import pandas as pd
from pathlib import Path
from PIL import Image

# Project root = parent of the Scripts folder
BASE = Path(__file__).resolve().parent.parent
ROOT = BASE / "Data"
OUT = BASE / "dataset"
CSV_PATH = BASE / "CSV_Files" / "labels.csv"
EXTS = {".jpg", ".jpeg", ".png", ".bmp"}

# (group folder, split folder) -> YOLO split name
sources = {
    ("Signs", "Sign_Data_Training"): "train",
    ("Signs", "Sign_Data_Validation"): "val",
    ("Signs", "Sign_Data_Testing"): "test",
    ("StopLights", "Light_Data_Training"): "train",
    ("StopLights", "Light_Data_Validation"): "val",
    ("StopLights", "Light_Data_Testing"): "test",
}

df = pd.read_csv(CSV_PATH).rename(columns={"class": "label"})
classes = sorted(df["label"].unique())
class_id = {c: i for i, c in enumerate(classes)}
groups = {f: g for f, g in df.groupby("filename")}

# --- DIAGNOSTIC ---
disk = {}
for (group, folder), split in sources.items():
    d = ROOT / group / folder
    if d.exists():
        disk.setdefault(group, []).extend(p.name for p in d.rglob("*") if p.suffix.lower() in EXTS)

csv_names = set(df["filename"])
for group, names_on_disk in disk.items():
    hits = sum(n in csv_names for n in names_on_disk)
    print(f"{group}: {hits}/{len(names_on_disk)} images found in CSV")
    print("  disk samples:", names_on_disk[:3])

print("CSV samples:", list(csv_names)[:3], "...", sorted(csv_names)[-3:])
print("CSV rows per prefix:", df["label"].str.split("_").str[0].value_counts().to_dict())
# --- END DIAGNOSTIC ---

for s in ("train", "val", "test"):
    (OUT / "images" / s).mkdir(parents=True, exist_ok=True)
    (OUT / "labels" / s).mkdir(parents=True, exist_ok=True)

missing = 0
total = 0
for (group, folder), split in sources.items():
    src_dir = ROOT / group / folder
    if not src_dir.exists():
        print(f"WARNING: folder not found: {src_dir}")
        continue
    for img in src_dir.rglob("*"):
        if img.suffix.lower() not in EXTS:
            continue
        total += 1
        new_name = f"{group}_{img.name}"          
        with Image.open(img) as im:
            w, h = im.size
        lines = []
        if img.name in groups:
            for r in groups[img.name].itertuples():
                xc = (r.xmin + r.xmax) / 2 / w
                yc = (r.ymin + r.ymax) / 2 / h
                bw = (r.xmax - r.xmin) / w
                bh = (r.ymax - r.ymin) / h
                lines.append(f"{class_id[r.label]} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
        else:
            missing += 1
        shutil.copy(img, OUT / "images" / split / new_name)
        (OUT / "labels" / split / f"{Path(new_name).stem}.txt").write_text("\n".join(lines))

names = "\n".join(f"  {i}: {c}" for c, i in class_id.items())
(OUT / "data.yaml").write_text(
    f"path: {OUT.resolve().as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n{names}\n"
)
print("Classes:", class_id)
print(f"Images processed: {total}, with no CSV rows: {missing}")