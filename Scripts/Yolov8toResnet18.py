""" 
This file runs the yolo model then the given resnet model and reports on all
it will give infomation on just yolo to using resnet with thresholds of 
.3 .5 .7. 9

AI was used to help generate this so the data matched what is given on the yoloV8 run for
consitency

"""

import numpy as np, torch, torch.nn as nn, yaml
from pathlib import Path
from PIL import Image
from torchvision import models, transforms as T
from ultralytics import YOLO
from ultralytics.utils.metrics import ap_per_class, box_iou

SPLIT = "test"                    # tune T on val, then run once on "test"  - "val" 
CONF = 0.05                      # low, so ResNet has candidates to judge
THRESHOLDS = [None, 0.5]   # None = YOLO alone; else drop box if p(background) >= T  None, 0.3, 0.5, 0.7, 0.9
DS = Path("dataset")
names = yaml.safe_load(open(DS / "data.yaml"))["names"]
iouv = np.linspace(0.5, 0.95, 10)

yolo = YOLO("models/signs_lights_v2/weights/best.pt")
ckpt = torch.load("models/resnet18_best.pt", map_location="cuda")
classes = ckpt["classes"]
resnet = models.resnet18()
resnet.fc = nn.Linear(resnet.fc.in_features, len(classes))
resnet.load_state_dict(ckpt["model"])
resnet.eval().cuda()
bg = classes.index("background") if "background" in classes else None
if bg is None:
    print("WARNING: ResNet has no background class, so it can't filter anything.")

tf = T.Compose([T.Resize((224, 224)), T.ToTensor(),
                T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

# ---- 1. Run both models once, cache everything ----
cache = []
for img_path in sorted((DS / "images" / SPLIT).glob("*")):
    im = Image.open(img_path).convert("RGB")
    W, H = im.size
    gt = []
    for line in (DS / "labels" / SPLIT / f"{img_path.stem}.txt").read_text().splitlines():
        if line.strip():
            c, xc, yc, w, h = map(float, line.split())
            gt.append([c, (xc-w/2)*W, (yc-h/2)*H, (xc+w/2)*W, (yc+h/2)*H])
    gt = np.array(gt).reshape(-1, 5)

    b = yolo.predict(str(img_path), conf=CONF, verbose=False, device=0)[0].boxes
    boxes = b.xyxy.cpu().numpy()
    pbg = np.zeros(len(boxes))
    if bg is not None and len(boxes):
        crops = torch.stack([tf(im.crop(tuple(map(int, bx)))) for bx in boxes]).cuda()
        with torch.no_grad():
            pbg = resnet(crops).softmax(1)[:, bg].cpu().numpy()
    cache.append((gt, boxes, b.conf.cpu().numpy(), b.cls.cpu().numpy(), pbg))

# ---- 2. Match predictions to labels at IoU 0.50 to 0.95 ----
def match(boxes, cls, gt):
    correct = np.zeros((len(boxes), 10), bool)
    if len(boxes) == 0 or len(gt) == 0:
        return correct
    iou = box_iou(torch.from_numpy(gt[:, 1:]).float(), torch.from_numpy(boxes).float()).numpy()
    iou = iou * (gt[:, 0:1] == cls[None])            # classes must agree
    for i, t in enumerate(iouv):
        x = np.array(np.nonzero(iou >= t)).T
        if len(x):
            m = np.concatenate([x, iou[x[:, 0], x[:, 1]][:, None]], 1)
            m = m[m[:, 2].argsort()[::-1]]
            m = m[np.unique(m[:, 1], return_index=True)[1]]
            m = m[np.unique(m[:, 0], return_index=True)[1]]
            correct[m[:, 1].astype(int), i] = True
    return correct

# ---- 3. Report, YOLO-style ----
def report(T_):
    tp, conf, pcls, tcls = [], [], [], []
    for gt, boxes, cf, cl, pbg in cache:
        keep = np.ones(len(boxes), bool) if T_ is None else pbg < T_
        tp.append(match(boxes[keep], cl[keep], gt))
        conf.append(cf[keep]); pcls.append(cl[keep]); tcls.append(gt[:, 0])
    tp, conf, pcls, tcls = map(np.concatenate, (tp, conf, pcls, tcls))
    res = ap_per_class(tp, conf, pcls, tcls)
    p, r, ap, ci = res[2], res[3], res[5], res[6]    # indexes per current Ultralytics
    label = "YOLO alone" if T_ is None else f"YOLO + ResNet filter, drop if p(bg) >= {T_}"
    print(f"\n=== {label} ({SPLIT}) ===")
    print(f"{'Class':<26}{'Inst':>6}{'P':>8}{'R':>8}{'mAP50':>8}{'mAP50-95':>10}")
    for k, c in enumerate(ci.astype(int)):
        print(f"{names[c]:<26}{int((tcls == c).sum()):>6}{p[k]:>8.3f}{r[k]:>8.3f}"
              f"{ap[k, 0]:>8.3f}{ap[k].mean():>10.3f}")
    print(f"{'all':<26}{len(tcls):>6}{p.mean():>8.3f}{r.mean():>8.3f}"
          f"{ap[:, 0].mean():>8.3f}{ap.mean():>10.3f}")
    print(f"boxes kept: {len(conf)}")

for T_ in THRESHOLDS:
    report(T_)