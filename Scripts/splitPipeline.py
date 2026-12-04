"""
This file will have the split data pipeline as follows 

Input---->YOLOv8 --> Sign? --- > Harris/NNDR --|
                |                            |
                +--> Light ---> HSV ---|     |
                |                      |     |
                V                      |     |
                +-------`---------------+-----+---> Output           
"""


import torch, cv2, numpy as np, pandas as pd
from pathlib import Path
from PIL import Image
from ultralytics import YOLO
from ultralytics.utils.metrics import ap_per_class, box_iou
from scipy.signal import correlate2d
from scipy.ndimage import gaussian_filter, maximum_filter

SPLIT = "test"
CONF = 0.05           #The confidence level for yolo to box or not
DS = Path("dataset")

#The trained yolo model (using the best weights)
yolo = YOLO("models/signs_lights_v2/weights/best.pt")
NAME_TO_ID = {name: i for i, name in yolo.names.items()}

# Parameters for Harris corner detection and NNDR
SIGN_SIZE = 96
HARRIS_SIGMA = 2.0
THRESH_FRAC = 0.01
MAX_PTS = 40
HALF = 8
NNDR_THRESH = 0.8
MIN_MATCHES = 4
REFS_PER_CLASS = 10



# Parameters for HSV
LIGHTCOLORS = {
    "green" : ["light_go"],
    "yellow" : ["light_warning", "light_warningLeft"],
    "red" : ["light_stop", "light_stopLeft"],
}

HUE_RANGES = {
    "red": [(0, 10), (165,179)],
    "yellow": [(15, 35)],
    "green": [(40, 90)],
}
MIN_S, MIN_V = 80, 120
COLOR_TO_CLASS = {"green": "light_go", "yellow": "light_warning", "red": "light_stop"}
CLASS_TO_COLOR = {c: col for col, cs in LIGHTCOLORS.items() for c in cs}

def load_gt(img_path, W, H):
    gt = []
    for line in (DS / "labels" / SPLIT / f"{img_path.stem}.txt").read_text().splitlines():
        if line.strip():
            c, xc, yc, w, h = map(float, line.split())
            gt.append([c, (xc-w/2)*W, (yc-h/2)*H, (xc+w/2)*W, (yc+h/2)*H])
    return np.array(gt).reshape(-1, 5)

def run_image(img_path):
    """YOLO + router on one image. Returns the PIL image and one dict per box."""
    im = Image.open(img_path).convert("RGB")
    res = yolo.predict(str(img_path), conf=CONF, verbose=False, device=0)[0]
    rows = []
    for box in res.boxes:
        name = res.names[int(box.cls)]
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        out = process_box(name, float(box.conf), im.crop((x1, y1, x2, y2)))
        rows.append({"box": [x1, y1, x2, y2], "conf": float(box.conf), "yolo": name,
                     "final": out["class"], "keep": out["keep"], "action": out["action"]})
    return im, rows

def yolo_run(limit=None):
    cache, log = [], []
    for img_path in sorted((DS / "images" / SPLIT).glob("*"))[:limit]:
        im, rows = run_image(img_path)
        gt = load_gt(img_path, *im.size)
        cache.append((gt,
                      np.array([r["box"] for r in rows], float).reshape(-1, 4),
                      np.array([r["conf"] for r in rows]),
                      np.array([NAME_TO_ID[r["final"]] for r in rows], float),
                      np.array([r["keep"] for r in rows], bool),
                      np.array([NAME_TO_ID[r["yolo"]] for r in rows], float)))   # original class
        log += [{"image": img_path.name, **r} for r in rows]
    return cache, log

def process_box(name, conf, crop_pil):
    """Return dict with the final class and whether to keep the box."""
    if name.startswith("light_"):
        return route_light(name,conf, crop_pil)
    return harrisNNDR(crop_pil, name)


def to_luma(img255):
    return 0.299 * img255[:, :, 0] + 0.587 * img255[:, :, 1] + 0.114 * img255[:, :, 2]

def load_rgb255(crop_img):
    c = crop_img.convert("RGB").resize((SIGN_SIZE, SIGN_SIZE), Image.BILINEAR)
    return np.asarray(c, dtype=np.float64)

GX = np.array([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]) / 8.0
GY = GX.T

def compute_gradients(img_gray, sigma, gaussian_filter, correlate2d):
    smoothed = gaussian_filter(img_gray, sigma=sigma, mode="reflect") if sigma > 0 else img_gray
    Ix = correlate2d(smoothed, GX, mode="same", boundary="symm")
    Iy = correlate2d(smoothed, GY, mode="same", boundary="symm")
    return Ix, Iy

REFS = None
def harrisNNDR(crop_img, yolo_name):
    global REFS

    def describe(img):
        img_gray = to_luma(load_rgb255(img))

        Ix, Iy = compute_gradients(img_gray, 0.5, gaussian_filter, correlate2d)
        Ixx = gaussian_filter(Ix**2, sigma=HARRIS_SIGMA, mode="reflect")
        Iyy = gaussian_filter(Iy**2, sigma=HARRIS_SIGMA, mode="reflect")
        Ixy = gaussian_filter(Ix*Iy, sigma=HARRIS_SIGMA, mode="reflect")

        detA = Ixx * Iyy - Ixy**2
        traceA = Ixx + Iyy
        R = detA - 0.06 * traceA**2

        thresh = THRESH_FRAC * R.max()
        local_max = (R == maximum_filter(R, size=9)) & (R > thresh)
        ys, xs = np.nonzero(local_max)
        order = np.argsort(-R[ys, xs])[:MAX_PTS]
        xs, ys = xs[order], ys[order]
    
        H, W = img_gray.shape
        descs = []

        for x, y in zip(xs, ys):
            if x - HALF < 0 or x + HALF >= W or y - HALF < 0 or y + HALF >= H:
                continue
            patch = img_gray[y - HALF : y + HALF, x - HALF : x + HALF]
            descs.append((patch - patch.mean()) / (patch.std() + 1e-6))
        if len(descs) == 0:
            return np.zeros((0, (2 * HALF) ** 2))
        return np.stack(descs).reshape(len(descs), -1)
    
    def count_nndr(DA, DB):
        if len(DA) == 0 or len(DB) == 0:
            return 0
        dists = np.linalg.norm(DA[:, None, :] - DB[None, :, :], axis=2)
        n_matches = 0
        for i in range(dists.shape[0]):
            order = np.argsort(dists[i])
            d1, d2 = dists[i, order[0]], dists[i, order[1]]
            if d1 / max(d2, 1e-9) < NNDR_THRESH:
                n_matches += 1
        return n_matches
    if REFS is None:
        REFS = {}
        for folder in sorted(Path("crops/train").glob("sign_*")):
            files = sorted(folder.glob("*.png"))
            step = max(1, len(files) // REFS_PER_CLASS)
            feats = [describe(Image.open(p)) for p in files[::step][:REFS_PER_CLASS]]
            REFS[folder.name] = [f for f in feats if len(f) >= 2]

    D = describe(crop_img)
    
    if not REFS:
        raise RuntimeError("No reference crops found in crops/train/sign_*; run make_crops.py first")

    if len(D) == 0:
        return {"class": yolo_name, "keep": False, "action": "reject"}

    scores = {cls:max((count_nndr(D, r) for r in refs), default=0) for cls, refs in REFS.items()}
    best = max(scores, key=scores.get)

    if scores[best] < MIN_MATCHES:
        return {"class": yolo_name, "keep": False, "action": "reject"}
    if best == yolo_name or scores.get(yolo_name, 0) >= 0.8 * scores[best]:
        return {"class": yolo_name, "keep": True, "action": "keep"}
    return {"class": best, "keep": True, "action": "relabel"}

def HSV(crop, min_pixels=3):
    if crop is None or crop.size == 0:
        return "unknown", 0.0, {}

    h, w = crop.shape[:2]
    if max(h, w) < 40:
        s = 40 / max(h, w )
        crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST)

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    H, S, V =  hsv[...,0],hsv[...,1], hsv[...,2]
    lit = (S >= MIN_S) & (V >= MIN_V)

    counts = {}
    for name, ranges in HUE_RANGES.items():
        m = np.zeros_like(lit)
        for low, high in ranges:
            m |= (H >= low) & (H <= high)
        counts[name] = int((m & lit).sum())

    total = sum(counts.values())
    if total < min_pixels:
        return "unknown", 0.0, counts
    best = max(counts, key=counts.get)
    return best, counts[best] / total, counts


def route_light(name, conf, crop_pil):
    crop_bgr = cv2.cvtColor(np.array(crop_pil), cv2.COLOR_RGB2BGR)
    color, score, _ = HSV(crop_bgr)
    expected = CLASS_TO_COLOR[name]
    final = name
    if color not in ("unknown", expected) and score >= 0.7:
        final = COLOR_TO_CLASS[color]
    return {"class": final, "keep": True, "action": "hsv"}

iouv = np.linspace(0.5, 0.95, 10)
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


def report(cache, label, use_keep=True):
    tp, conf, pcls, tcls, rows = [], [], [], [], []
    for gt, boxes, cf, cl, keep in cache:
        k = keep if use_keep else np.ones(len(boxes), bool)
        tp.append(match(boxes[k], cl[k], gt))
        conf.append(cf[k]); pcls.append(cl[k]); tcls.append(gt[:, 0])
        
    tp, conf, pcls, tcls = map(np.concatenate, (tp, conf, pcls, tcls))
    res = ap_per_class(tp, conf, pcls, tcls)
    p, r, ap, ci = res[2], res[3], res[5], res[6]    # indexes per current Ultralytics
    print(f"\n=== {label} ({SPLIT}) ===")
    print(f"{'Class':<26}{'Inst':>6}{'P':>8}{'R':>8}{'mAP50':>8}{'mAP50-95':>10}")
    for k, c in enumerate(ci.astype(int)):
        rows.append({"run": label, "class": yolo.names[c], "inst": int((tcls == c).sum()),
             "P": p[k], "R": r[k], "mAP50": ap[k, 0], "mAP50-95": ap[k].mean()})
        print(f"{yolo.names[c]:<26}{int((tcls == c).sum()):>6}{p[k]:>8.3f}{r[k]:>8.3f}"
              f"{ap[k, 0]:>8.3f}{ap[k].mean():>10.3f}")
    print(f"{'all':<26}{len(tcls):>6}{p.mean():>8.3f}{r.mean():>8.3f}"
          f"{ap[:, 0].mean():>8.3f}{ap.mean():>10.3f}")
    rows.append({"run": label, "class": "all", "inst": len(tcls),
                 "P": p.mean(), "R": r.mean(), "mAP50": ap[:, 0].mean(), "mAP50-95": ap.mean()})
    print(f"boxes kept: {len(conf)}")
    return rows


def main():
    cache, log = yolo_run()          
    base = [(g, b, c, o, np.ones(len(b), bool)) for g, b, c, cl, k, o in cache]
    routed = [(g, b, c, cl, k) for g, b, c, cl, k, o in cache]
    rows = report(base, "YOLO alone") + report(routed, "YOLO + HSV (lights) + Harris/NNDR (signs)")

    out = Path("models/pipeline_eval"); out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / f"metrics_{SPLIT}.csv", index=False)
    df = pd.DataFrame(log)
    df.to_csv(out / f"boxes_{SPLIT}.csv", index=False)
    print("\nWhat the second stage did, by YOLO class:")
    print(df.groupby(["yolo", "action"]).size().unstack(fill_value=0))

if __name__ == "__main__":
    main()