"""
evaluate.py - Phase 6
Runs predict.py on every photo listed in test_photos/ground_truth.csv, compares the
predicted cards and hand with the true ones, and prints the numbers for the slides.

Outputs:
  outputs/results.csv            one row per photo (true vs predicted, correct yes/no)
  outputs/predictions/*_pred.jpg annotated images (from predict.py)

Usage (from the Final folder):
    python3 evaluate.py
"""

import csv
from collections import Counter
from pathlib import Path

from ultralytics import YOLO

import predict
from src.hand_eval import evaluate_hand

PROJECT_DIR = Path(__file__).resolve().parents[1]
PHOTOS = PROJECT_DIR / "Final" / "test_photos"
GROUND_TRUTH = PHOTOS / "ground_truth.csv"
RESULTS = PROJECT_DIR / "Final" / "outputs" / "results.csv"


def load_truth():
    with open(GROUND_TRUTH, newline="") as f:
        return [{**r, "true_set": set(r["true_cards"].split())} for r in csv.DictReader(f)]


def main():
    truth = load_truth()
    predict.OUT_DIR.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(predict.MODEL))

    rows = []
    for t in truth:
        cards, pred_hand, method = predict.run(model, PHOTOS / t["filename"])
        pred_set = {c["label"] for c in cards if c["label"]}
        n_right = len(pred_set & t["true_set"])
        rows.append({
            "filename": t["filename"],
            "true_cards": t["true_cards"],
            "pred_cards": " ".join(c["label"] or "?" for c in cards),
            "cards_correct": n_right,
            "wrong_reads": " ".join(sorted(pred_set - t["true_set"])),
            "missed": " ".join(sorted(t["true_set"] - pred_set)),
            "true_hand": t["true_hand"],
            "pred_hand": pred_hand,
            "hand_correct": pred_hand == t["true_hand"],
            "all_5_correct": pred_set == t["true_set"],
            "method": method.split(",")[0],
            "notes": t["notes"],
        })

    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

    # ---------------- Summary for the slides ----------------
    n = len(rows)
    cards = sum(r["cards_correct"] for r in rows)
    hands = sum(r["hand_correct"] for r in rows)
    exact = sum(r["all_5_correct"] for r in rows)
    print("\n=== Real-world test results ===")
    print(f"Photos:                 {n}")
    print(f"Cards correct:          {cards}/{5 * n} ({cards / (5 * n):.0%})")
    print(f"Hand name correct:      {hands}/{n} ({hands / n:.0%})")
    print(f"All 5 cards correct:    {exact}/{n} ({exact / n:.0%})")

    print("\nBy method:")
    for m in sorted({r["method"] for r in rows}):
        sub = [r for r in rows if r["method"] == m]
        print(f"  {m:12s} {len(sub):2d} photos | hands {sum(r['hand_correct'] for r in sub)}/{len(sub)}"
              f" | cards {sum(r['cards_correct'] for r in sub)}/{5 * len(sub)}")

    print("\nBy true hand type (hand name correct):")
    for hand, cnt in Counter(r["true_hand"] for r in rows).most_common():
        ok = sum(r["hand_correct"] for r in rows if r["true_hand"] == hand)
        print(f"  {hand:16s} {ok}/{cnt}")

    print("\nMost common wrong reads (predicted label that isn't in the photo):")
    wrong = Counter(c for r in rows for c in r["wrong_reads"].split())
    print("  " + ", ".join(f"{c} x{k}" for c, k in wrong.most_common(10)))
    print("Most often missed true cards:")
    missed = Counter(c for r in rows for c in r["missed"].split())
    print("  " + ", ".join(f"{c} x{k}" for c, k in missed.most_common(10)))

    # Candidates for the success / failure slides
    successes = [r["filename"] for r in rows if r["all_5_correct"]]
    failures = sorted((r for r in rows if not r["hand_correct"]), key=lambda r: r["cards_correct"])
    print(f"\nSuccess candidates (all 5 cards right): {', '.join(successes)}")
    print("Failure candidates (wrong hand):")
    for r in failures:
        note = f" [{r['notes']}]" if r["notes"] else ""
        print(f"  {r['filename']}: {r['true_hand']} -> {r['pred_hand']} ({r['cards_correct']}/5 cards){note}")
    print(f"\nPer-photo details saved to {RESULTS}")


if __name__ == "__main__":
    main()
