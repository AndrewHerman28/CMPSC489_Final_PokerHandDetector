import sys
import time
from collections import Counter, deque
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

import predict

PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_VIDEO = PROJECT_DIR / "Final" / "PokerHandsTestVideo.mov"
OUT_DIR = PROJECT_DIR / "Final" / "outputs"

PREDICT_EVERY = 6      # run the model on every 6th frame (5x per second at 30 fps)
SMOOTH_WINDOW = 5      # banner = most common hand over the last 5 predictions (~1 s)
MAX_SIDE = 1920        # downscale larger frames before processing

predict.SAVE_CROPS = False   # don't write crop images for every video frame


def run_pipeline(model, frame):
    """Same logic as predict.run(), but returns the cards and hand instead of saving a file."""
    cards = predict.detect_card_first(model, frame, "video")
    if cards is None:
        cards, _ = predict.detect_whole_image(model, frame)
    return cards, predict.classify(cards)


def draw(frame, cards, hand, live):
    img = frame.copy()
    scale = max(img.shape[:2]) / 1000
    thick = max(2, int(2 * scale))
    for c in cards:
        for label, conf, poly in c["boxes"]:
            color = (0, 255, 0) if label == c["label"] else (0, 165, 255)   # orange = outvoted label
            cv2.polylines(img, [poly], True, color, max(1, thick // 2))
        if c.get("outline") is not None:
            cv2.polylines(img, [c["outline"].astype(np.int32)], True, (255, 255, 0), thick)
            x, y = c["outline"].min(axis=0).astype(int)
        else:
            x, y = c["boxes"][0][2].reshape(-1, 2).min(axis=0)
        cv2.putText(img, f"{c['label'] or '?'} {c['conf']:.2f}", (int(x), max(int(y) - 8, int(90 * scale))),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8 * scale, (255, 255, 0), thick)

    # Banner: smoothed hand (large) + this prediction's raw result (small)
    bh = int(80 * scale)
    cv2.rectangle(img, (0, 0), (img.shape[1], bh), (0, 0, 0), -1)
    cv2.putText(img, hand, (int(15 * scale), int(48 * scale)), cv2.FONT_HERSHEY_SIMPLEX,
                1.3 * scale, (255, 255, 255), max(2, int(3 * scale)))
    cv2.putText(img, f"this frame: {live}", (int(15 * scale), int(72 * scale)), cv2.FONT_HERSHEY_SIMPLEX,
                0.55 * scale, (180, 180, 180), max(1, int(1.5 * scale)))
    return img


def open_writer(path, fps, size):
    for codec in ("avc1", "mp4v"):           # avc1 (H.264) plays in QuickTime; mp4v is the fallback
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps, size)
        if writer.isOpened():
            return writer, codec
    raise RuntimeError("Could not open a video writer")


def main():
    video = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_VIDEO
    cap = cv2.VideoCapture(str(video))       # OpenCV applies the phone's rotation automatically
    if not cap.isOpened():
        raise FileNotFoundError(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    model = YOLO(str(predict.MODEL))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"{video.stem}_pred.mp4"
    writer = None

    recent = deque(maxlen=SMOOTH_WINDOW)
    cards, live, shown = [], "...", "..."
    start = time.time()
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        k = MAX_SIDE / max(frame.shape[:2])
        if k < 1:
            frame = cv2.resize(frame, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        if writer is None:
            writer, codec = open_writer(out_path, fps, (frame.shape[1], frame.shape[0]))

        if i % PREDICT_EVERY == 0:
            cards, live = run_pipeline(model, frame)
            recent.append(live)
            shown = Counter(recent).most_common(1)[0][0]
            done = i + 1
            eta = (time.time() - start) / done * (total - done)
            print(f"\rframe {done}/{total}  {live:<32s}  ~{eta / 60:.1f} min left", end="", flush=True)

        writer.write(draw(frame, cards, shown, live))
        i += 1

    cap.release()
    writer.release()
    print(f"\nSaved {out_path}  ({i} frames, codec {codec}, {(time.time() - start) / 60:.1f} min)")


if __name__ == "__main__":
    main()
