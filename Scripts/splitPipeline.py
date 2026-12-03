"""
This file will have the split data pipeline as follows 

Input---->YOLOv8 --> Sign? --- > Harris/NNDR --|
                |                            |
                +--> Light ---> HSV ---|     |
                |                      |     |
                V                      |     |
                +-------`---------------+-----+---> Output           
"""


import cv2, numpy as np
from pathlib import Path
from PIL import Image
from ultralytics import YOLO
from ultralytics.utils.metrics import ap_per_class, box_iou
from scipy.signal import correlate2d
from scipy.ndimage import gaussian_filter, maximum_filter, map_coordinates

SPLIT = "test"
CONF = 0.05           #The confidence level for yolo to box or not
THRESHOLD = 0.10      #Yolo pass over required threshold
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

CLASS_TO_COLOR = {c: col for col, cs in LIGHTCOLORS.items() for c in cs}

# Running of model
def yolo_run():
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
        boxes, confs, clss, kept_flags = [], [], [], []
        for box in b.boxes:
            name = b.names[int(box.cls)]
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            out = process_box(name, float(box.conf), im.crop((x1, y1, x2, y2)))
            boxes.append([x1, y1, x2, y2])
            confs.append(float(box.conf))
            clss.append(NAME_TO_ID[out["class"]])   
            kept_flags.append(out["keep"])

        cache.append((gt,
                      np.array(boxes, dtype=float).reshape(-1, 4),
                      np.array(confs),
                      np.array(clss, dtype=float),
                      np.array(kept_flags, dtype=bool)))
    return cache

def process_box(name, conf, crop_pil):
    """Return dict with the final class and whether to keep the box."""
    if name.startswith("light_"):
        return HSV(name, conf, crop_pil)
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

    if len(D) == 0:
        return {"class": yolo_name, "keep": False, "action": "reject"}

    scores = {cls:max((count_nndr(D, r) for r in refs), default=0) for cls, refs in REFS.items()}
    best = max(scores, key=scores.get)

    if scores[best] < MIN_MATCHES:
        return {"class": yolo_name, "keep": False, "action": "reject"}
    if best == yolo_name or scores.get(yolo_name, 0) >= 0.8 * scores[best]:
        return {"class": yolo_name, "keep": True, "action": "keep"}
    return {"class": yolo_name, "keep": False, "action": "relabel"}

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


