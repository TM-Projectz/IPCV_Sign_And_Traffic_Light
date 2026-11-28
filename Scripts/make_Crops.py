"""
This script makes a set of cropped images for the ResNet50 to train on

"""

from pathlib import Path
from PIL import Image
import yaml

BASE = Path(__file__).resolve().parent.parent
DS, OUT = BASE / "dataset", BASE / "crops"
names = yaml.safe_load(open(DS / "data.yaml"))["names"]

#This padding size and min could probably be tuned if project was to be revisited
PAD, MIN_SIZE = 0.15, 8 


for split in ("train", "val", "test"):
    for lf in (DS / "labels" / split).glob("*.txt"):
        img_path = next((p for p in (DS / "images" / split).glob(f"{lf.stem}.*")), None)
        if img_path is None:
            continue
        with Image.open(img_path) as im:
            im = im.convert("RGB")
            W, H = im.size
            for i, line in enumerate(lf.read_text().splitlines()):
                if not line.strip():
                    continue
                c, xc, yc, w, h = line.split()
                xc, yc, w, h = float(xc) * W, float(yc) * H, float(w) * W, float(h) * H
                if w < MIN_SIZE or h < MIN_SIZE:
                    continue
                x1, y1 = max(0, xc - w / 2 * (1 + PAD)), max(0, yc - h / 2 * (1 + PAD))
                x2, y2 = min(W, xc + w / 2 * (1 + PAD)), min(H, yc + h / 2 * (1 + PAD))
                d = OUT / split / names[int(c)]
                d.mkdir(parents=True, exist_ok=True)
                im.crop((int(x1), int(y1), int(x2), int(y2))).save(d / f"{lf.stem}_{i}.png")