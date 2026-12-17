"""
Step 2 - Fine-tune YOLO on our duck.

Starts from the COCO-pretrained yolo11n.pt (transfer learning), so ~80 photos are enough.
save_period=1 keeps a checkpoint after every epoch -> used by epoch_snapshots.py
for the "growth of one model" slide.

Usage:
    python train.py                 # GPU if available, otherwise CPU
    python train.py --epochs 30     # quicker run on CPU

Result: runs/duck/train/weights/best.pt
"""
import argparse
from pathlib import Path

import torch
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="yolo11n.pt")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()

    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"Training on: {'GPU' if device == 0 else 'CPU'}")

    model = YOLO(args.model)
    model.train(
        data="duck.yaml",
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        project=str(Path(__file__).resolve().parent / "runs" / "duck"),  # absolute, so it lands in runs/duck/train
        name="train",
        exist_ok=True,
        save_period=1,   # checkpoint every epoch for the snapshot slide
        patience=0,      # don't stop early - we want all the snapshots
        workers=0,       # avoids multiprocessing issues on Windows
        plots=True,      # saves results.png (loss curve) for the slides
    )


if __name__ == "__main__":
    main()
