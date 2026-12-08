"""
predict.py - Phase 5
Detects the cards in a photo, names the poker hand, and saves an annotated image
to outputs/predictions/.

Pipeline (card-first):
  1. OpenCV finds each card's outline (white cards on a darker background).
  2. Each card is cropped and straightened, then placed on a dark 640x640 canvas at
     3 sizes (card height = 20%, 25%, 30% of the frame) - the size range the model
     reads best, measured on real test photos (a card filling the frame is rarely detected).
  3. All corner detections from all 3 sizes vote for that card's label
     (confidences of the same label add up; both corners agreeing wins).
  4. Labels are assigned greedily by score, so two physical cards can never
     get the same label (the weaker card falls back to its next-best label).
Fallback: if exactly 5 cards can't be outlined (cards touching/overlapping, light
background), it runs the old whole-image method at imgsz=1280 with the adaptive
confidence threshold and duplicate-label removal.

Usage:
    python3 predict.py test_photos/IMG_0001.jpg
    python3 predict.py test_photos/
"""

import sys
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from src.hand_eval import evaluate_hand

PROJECT_DIR = Path(__file__).resolve().parents[1]
MODEL = PROJECT_DIR / "Final" / "models" / "best.pt"
OUT_DIR = PROJECT_DIR / "Final" / "outputs" / "predictions"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}  # iPhone HEIC photos: export/convert to JPG first

CARDS_NEEDED = 5

# --- Card-first settings ---
CROP_W, CROP_H = 400, 560        # straightened card size (2.5 x 3.5 in. card ratio)
CANVAS = 640                     # model input size
CARD_SCALES = (0.20, 0.25, 0.30) # card height as a fraction of the canvas; votes are pooled
BG_COLOR = (35, 35, 35)          # dark background around the card, like the training images
CARD_MIN_CONF = 0.05             # corner detections below this are ignored
MIN_AREA_FRAC = 0.003            # a card outline must cover 0.3%-20% of the photo
MAX_AREA_FRAC = 0.20
MAX_COLORED_FRAC = 0.40          # >40% strongly colored pixels = colored object, not a card
MIN_REL_BRIGHTNESS = 0.85        # cards must be at least 85% as bright as the brightest card
OUTLINE_GROW = 0.06              # enlarge each outline 6% so corner symbols aren't cut off
SAVE_CROPS = True                # save the straightened crops (useful for the slides/debugging)

# --- Fallback (whole-image) settings ---
FULL_IMGSZ = 1280
CONF_START, CONF_STEP, CONF_MIN = 0.70, 0.05, 0.10


# ======================================================================
# 1. Find card outlines
# ======================================================================
def order_points(pts):
    """Order 4 points as top-left, top-right, bottom-right, bottom-left."""
    pts = np.array(pts, dtype=np.float32).reshape(4, 2)
    # Sort clockwise by angle around the center (works for any rotation, including 45 deg),
    # then start from the corner closest to the image's top-left.
    c = pts.mean(axis=0)
    pts = pts[np.argsort(np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0]))]
    start = np.argmin(pts.sum(axis=1))
    return np.roll(pts, -start, axis=0).astype(np.float32)


def find_cards(img):
    """Returns a list of 4-corner outlines (float32 arrays), one per card."""
    h, w = img.shape[:2]
    gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    sat, val = hsv[:, :, 1], hsv[:, :, 2]

    cards = []
    for c in contours:
        area = cv2.contourArea(c)
        if not (MIN_AREA_FRAC * h * w <= area <= MAX_AREA_FRAC * h * w):
            continue
        rect = cv2.minAreaRect(c)
        rw, rh = rect[1]
        if min(rw, rh) == 0:
            continue
        aspect = max(rw, rh) / min(rw, rh)          # ~1.4 flat; angled photos squash it toward 1.0
        fill = area / (rw * rh)                      # how rectangular the blob is
        if not (1.0 <= aspect <= 2.6 and fill >= 0.75):     # low-angle photos stretch far cards to ~2.4
            continue
        blob = np.zeros((h, w), np.uint8)
        cv2.drawContours(blob, [c], -1, 255, -1)
        inside = blob > 0
        if (sat[inside] > 60).mean() > MAX_COLORED_FRAC:  # cards are mostly white, not colored objects
            continue
        brightness = float(np.median(val[inside]))
        approx = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
        pts = approx if len(approx) == 4 else cv2.boxPoints(rect)
        cards.append((area, brightness, expand(order_points(pts), OUTLINE_GROW)))

    # Cards are the brightest objects: drop dimmer white-ish things (carpet, walls)
    if cards:
        top = max(b for _, b, _ in cards)
        cards = [(a, p) for a, b, p in cards if b >= MIN_REL_BRIGHTNESS * top]

    # More than 5 candidates: keep the 5 closest in size to the median (cards are all the same size)
    if len(cards) > CARDS_NEEDED:
        med = np.median([a for a, _ in cards])
        cards = sorted(cards, key=lambda ap: abs(ap[0] - med))[:CARDS_NEEDED]
    return [pts for _, pts in cards]


def expand(pts, frac):
    """Pushes the 4 corners outward from the center so the crop doesn't clip the corner index."""
    center = pts.mean(axis=0)
    return (center + (pts - center) * (1 + frac)).astype(np.float32)


def warp_card(img, pts):
    """Straightens one card to an upright CROP_W x CROP_H image (portrait).
    Returns (card_image, matrix_from_card_to_photo)."""
    tl, tr, br, bl = pts
    if np.linalg.norm(tr - tl) > np.linalg.norm(br - tr):   # long side is horizontal -> rotate 90 deg
        pts = np.array([tr, br, bl, tl], dtype=np.float32)
    dst = np.array([[0, 0], [CROP_W - 1, 0], [CROP_W - 1, CROP_H - 1], [0, CROP_H - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(pts, dst)
    card = cv2.warpPerspective(img, M, (CROP_W, CROP_H))
    M_inv = cv2.getPerspectiveTransform(dst, pts)
    return card, M_inv


def place_on_canvas(card, scale):
    """Centers the card on a dark CANVAS x CANVAS image at the given height fraction.
    Returns (canvas, (x0, y0, k)) where k = canvas pixels per card pixel."""
    h = int(CANVAS * scale)
    k = h / card.shape[0]
    w = int(card.shape[1] * k)
    canvas = np.full((CANVAS, CANVAS, 3), BG_COLOR, np.uint8)
    x0, y0 = (CANVAS - w) // 2, (CANVAS - h) // 2
    canvas[y0:y0 + h, x0:x0 + w] = cv2.resize(card, (w, h), interpolation=cv2.INTER_AREA)
    return canvas, (x0, y0, k)


# ======================================================================
# 2-4. Detect corners per card, vote, assign unique labels
# ======================================================================
def to_photo_coords(xyxy, placement, M_inv):
    """Maps a box from canvas coordinates back to a polygon in the original photo."""
    x0, y0, k = placement
    x1, y1, x2, y2 = xyxy
    x1, x2 = (x1 - x0) / k, (x2 - x0) / k
    y1, y2 = (y1 - y0) / k, (y2 - y0) / k
    corners = np.array([[[x1, y1]], [[x2, y1]], [[x2, y2]], [[x1, y2]]], dtype=np.float32)
    return cv2.perspectiveTransform(corners, M_inv).astype(np.int32)


def detect_card_first(model, img, stem):
    outlines = find_cards(img)
    if len(outlines) != CARDS_NEEDED:
        return None                                   # -> fallback

    straightened = [warp_card(img, pts) for pts in outlines]

    if SAVE_CROPS:
        crop_dir = OUT_DIR / "crops"
        crop_dir.mkdir(parents=True, exist_ok=True)
        for i, (card, _) in enumerate(straightened):
            cv2.imwrite(str(crop_dir / f"{stem}_card{i + 1}.jpg"), card)

    # Every card at every scale, in one batch
    jobs, canvases = [], []
    for ci, (card, _) in enumerate(straightened):
        for s in CARD_SCALES:
            canvas, placement = place_on_canvas(card, s)
            jobs.append((ci, placement))
            canvases.append(canvas)
    results = model.predict(canvases, imgsz=CANVAS, conf=CARD_MIN_CONF, device="cpu", verbose=False)

    # Per-card votes: label -> (summed confidence, max confidence)
    cards = [{"outline": pts, "votes": {}, "boxes": [], "label": None, "conf": 0.0} for pts in outlines]
    for (ci, placement), res in zip(jobs, results):
        M_inv = straightened[ci][1]
        for box in res.boxes:
            label, conf = model.names[int(box.cls)], float(box.conf)
            s, m = cards[ci]["votes"].get(label, (0.0, 0.0))
            cards[ci]["votes"][label] = (s + conf, max(m, conf))
            cards[ci]["boxes"].append((label, conf, to_photo_coords(box.xyxy[0].tolist(), placement, M_inv)))

    # Greedy assignment: strongest (card, label) pairs first; each label used once
    candidates = sorted(((s, m, i, lb) for i, c in enumerate(cards) for lb, (s, m) in c["votes"].items()),
                        reverse=True)
    used = set()
    for s, m, i, lb in candidates:
        if cards[i]["label"] is None and lb not in used:
            cards[i]["label"], cards[i]["conf"] = lb, m
            used.add(lb)

    # Order cards left-to-right (or top-to-bottom for a vertical layout)
    centers = np.array([c["outline"].mean(axis=0) for c in cards])
    axis = 0 if np.ptp(centers[:, 0]) >= np.ptp(centers[:, 1]) else 1
    return [cards[i] for i in np.argsort(centers[:, axis])]


# ======================================================================
# Fallback: whole image at high resolution
# ======================================================================
def thresholds():
    t = CONF_START
    while t >= CONF_MIN - 1e-9:
        yield round(t, 2)
        t -= CONF_STEP


def detect_whole_image(model, img):
    res = model.predict(img, imgsz=FULL_IMGSZ, conf=CONF_MIN, device="cpu", verbose=False)[0]
    dets = [(model.names[int(b.cls)], float(b.conf), [int(v) for v in b.xyxy[0].tolist()]) for b in res.boxes]
    for t in thresholds():
        best = {}
        for d in dets:
            if d[1] >= t and (d[0] not in best or d[1] > best[d[0]][1]):
                best[d[0]] = d
        if len(best) >= CARDS_NEEDED:
            break
    cards = []
    for label, conf, (x1, y1, x2, y2) in best.values():
        poly = np.array([[[x1, y1]], [[x2, y1]], [[x2, y2]], [[x1, y2]]], dtype=np.int32)
        cards.append({"outline": None, "label": label, "conf": conf, "boxes": [(label, conf, poly)]})
    return cards, t


# ======================================================================
# Classify, draw, run
# ======================================================================
def classify(cards):
    labels = [c["label"] for c in cards if c["label"]]
    if len(cards) != CARDS_NEEDED:
        return f"Found {len(cards)} cards (need {CARDS_NEEDED})"
    if len(labels) != CARDS_NEEDED:
        return f"{CARDS_NEEDED - len(labels)} card(s) unreadable"
    return evaluate_hand(labels)


def annotate(img, cards, banner, out_path):
    img = img.copy()
    scale = max(img.shape[:2]) / 1000
    thick = max(2, int(2 * scale))
    for c in cards:
        for label, conf, poly in c["boxes"]:                    # corner detections (thin, green)
            color = (0, 255, 0) if label == c["label"] else (0, 165, 255)   # orange = outvoted label
            cv2.polylines(img, [poly], True, color, max(1, thick // 2))
        if c["outline"] is not None:                             # card outline + final label (thick, cyan)
            cv2.polylines(img, [c["outline"].astype(np.int32)], True, (255, 255, 0), thick)
            x, y = c["outline"].min(axis=0).astype(int)
        else:
            x, y = c["boxes"][0][2].reshape(-1, 2).min(axis=0)
        text = f"{c['label'] or '?'} {c['conf']:.2f}"
        cv2.putText(img, text, (int(x), max(int(y) - 8, 20)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8 * scale, (255, 255, 0), thick)
    cv2.rectangle(img, (0, 0), (img.shape[1], int(60 * scale)), (0, 0, 0), -1)
    cv2.putText(img, banner, (int(15 * scale), int(42 * scale)), cv2.FONT_HERSHEY_SIMPLEX,
                1.1 * scale, (255, 255, 255), max(2, int(3 * scale)))
    cv2.imwrite(str(out_path), img)


def run(model, image_path):
    img = cv2.imread(str(image_path))
    stem = Path(image_path).stem
    cards = detect_card_first(model, img, stem)
    if cards is not None:
        method = "card-first"
    else:
        cards, t = detect_whole_image(model, img)
        method = f"whole-image, conf >= {t:.2f}"

    text = classify(cards)
    annotate(img, cards, f"{text}  [{method}]", OUT_DIR / f"{stem}_pred.jpg")
    summary = ", ".join(f"{c['label'] or '?'} ({c['conf']:.2f})" for c in cards)
    print(f"{Path(image_path).name}: {text}  |  {method}  |  cards: {summary}")
    return cards, text, method


def main():
    source = Path(sys.argv[1]) if len(sys.argv) > 1 else PROJECT_DIR / "Final" / "test_photos"
    print(f"Running on: {source}")
    images = sorted(p for p in source.iterdir() if p.suffix.lower() in IMG_EXTS) if source.is_dir() else [source]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(MODEL))
    for img in images:
        run(model, img)
    print(f"\nAnnotated images saved to {OUT_DIR}")


if __name__ == "__main__":
    main()