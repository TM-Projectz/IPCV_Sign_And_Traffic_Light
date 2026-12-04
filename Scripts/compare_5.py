"""
This was a script generated for the selection and showing of the 5 models
"""
import sys, torch, torch.nn as nn
from pathlib import Path
from PIL import Image, ImageDraw
from torchvision import models, transforms as T
from splitPipeline import yolo, run_image, DS, SPLIT

IMAGES = ["Signs_sample_007.png", "Signs_sample_250.png",          # <- your 5 chosen files
          "StopLights_daySequence1--00003.png", "StopLights_daySequence1--00007.png",
          "StopLights_daySequence1--00020.png"]
T_BG = 0.5
OUT = Path("models/compare_5"); OUT.mkdir(parents=True, exist_ok=True)

ckpt = torch.load("models/resnet18_best.pt", map_location="cuda")
classes = ckpt["classes"]
resnet = models.resnet18()
resnet.fc = nn.Linear(resnet.fc.in_features, len(classes))
resnet.load_state_dict(ckpt["model"]); resnet.eval().cuda()
bg = classes.index("background") if "background" in classes else None
if bg is None:
    print("WARNING: ResNet18 has no background class; its panel will keep every box.")
tf = T.Compose([T.Resize((224, 224)), T.ToTensor(),
                T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

def panel(im, items, title):
    im = im.copy(); d = ImageDraw.Draw(im)
    d.text((8, 8), title, fill="white")
    for box, label, color in items:
        d.rectangle(box, outline=color, width=2)
        d.text((box[0], max(0, box[1] - 11)), label, fill=color)
    s = 800 / im.width
    return im.resize((800, int(im.height * s)))

for name in IMAGES:
    path = DS / "images" / SPLIT / name
    if not path.exists():
        print("missing:", path); continue
    im, rows = run_image(path)            # YOLO + split router, once
    a, b, c = [], [], []
    print(f"\n{name}")
    for r in rows:
        lab = f"{r['yolo']} {r['conf']:.2f}"
        a.append((r["box"], lab, "lime"))                                   # YOLO alone

        crop = tf(im.crop(tuple(r["box"]))).unsqueeze(0).cuda()             # YOLO + ResNet18
        with torch.no_grad():
            pbg = float(resnet(crop).softmax(1)[0][bg]) if bg is not None else 0.0
        keep18 = pbg < T_BG
        b.append((r["box"], f"{lab} bg={pbg:.2f}", "lime" if keep18 else "red"))

        color = "red" if not r["keep"] else ("yellow" if r["final"] != r["yolo"] else "lime")   # split
        c.append((r["box"], f"{r['final']} [{r['action']}]", color))
        print(f"  {r['yolo']:<20} conf={r['conf']:.2f} | resnet18 bg={pbg:.2f} "
              f"{'keep' if keep18 else 'DROP'} | split {r['action']} -> {r['final']}")

    p = [panel(im, a, "YOLO alone"), panel(im, b, f"YOLO + ResNet18 (drop bg>={T_BG})"),
         panel(im, c, "YOLO + split (red=rejected, yellow=relabeled)")]
    sheet = Image.new("RGB", (800 * 3, p[0].height))
    for i, x in enumerate(p):
        sheet.paste(x, (800 * i, 0))
    sheet.save(OUT / f"{Path(name).stem}_compare.png")
print("saved to", OUT)