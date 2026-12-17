"""
Make the "snapshots of one model" image for slide 6 (tribute to "From Sketch to Software").

Runs the SAME photo through the checkpoints saved after epoch 1, 5, 20 and the final best.pt,
and puts the four results side by side.

Usage:
    python epoch_snapshots.py --image data/raw/duck_xxx.jpg
    python epoch_snapshots.py --image my.jpg --epochs 1 3 10 50

Output: slides/epoch_snapshots.jpg  (+ one file per epoch)
Note: Ultralytics names checkpoints epoch0.pt, epoch1.pt, ... (0-based),
so "epoch 1" in the slide = file epoch0.pt.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from run_paths import find_run_dir


def find_checkpoint(weights: Path, epoch: int) -> Path:
    """Return the checkpoint for a 1-based epoch, or the closest one available."""
    exact = weights / f"epoch{epoch - 1}.pt"
    if exact.exists():
        return exact
    available = sorted(weights.glob("epoch*.pt"), key=lambda p: int(p.stem[5:]))
    if not available:
        raise SystemExit(f"No epoch*.pt in {weights}. Did train.py run with save_period=1?")
    return min(available, key=lambda p: abs(int(p.stem[5:]) - (epoch - 1)))


def label(img, text):
    cv2.rectangle(img, (0, 0), (img.shape[1], 60), (0, 0, 0), -1)
    cv2.putText(img, text, (20, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 3)
    return img


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--run", default=None, help="default: the latest training run")
    parser.add_argument("--epochs", type=int, nargs="+", default=[1, 5, 20])
    parser.add_argument("--conf", type=float, default=0.05,
                        help="low threshold so early, unsure guesses are visible")
    args = parser.parse_args()

    run = Path(args.run) if args.run else find_run_dir()
    print(f"Run: {run}")
    weights = run / "weights"
    out = Path("slides")
    out.mkdir(exist_ok=True)

    stages = [(f"Epoch {e}", find_checkpoint(weights, e)) for e in args.epochs]
    stages.append(("Final", weights / "best.pt"))

    tiles = []
    for title, ckpt in stages:
        result = YOLO(str(ckpt))(args.image, conf=args.conf, verbose=False)[0]
        best = max((float(b.conf) for b in result.boxes), default=0.0)
        print(f"{title:>9s}  ({ckpt.name})  boxes={len(result.boxes)}  best conf={best:.2f}")
        tile = label(result.plot(), title)
        cv2.imwrite(str(out / f"snapshot_{title.replace(' ', '_').lower()}.jpg"), tile)
        tiles.append(tile)

    h = min(t.shape[0] for t in tiles)
    tiles = [cv2.resize(t, (int(t.shape[1] * h / t.shape[0]), h)) for t in tiles]
    gap = np.full((h, 20, 3), 255, dtype=np.uint8)
    row = tiles[0]
    for t in tiles[1:]:
        row = np.hstack([row, gap, t])
    cv2.imwrite(str(out / "epoch_snapshots.jpg"), row)
    print(f"Saved {out / 'epoch_snapshots.jpg'}")


if __name__ == "__main__":
    main()
