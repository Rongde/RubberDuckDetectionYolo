"""
Find the training run folder.

Newer Ultralytics versions put a relative project under runs/detect/, so a run
asked for at runs/duck/train can end up at runs/detect/runs/duck/train.
This returns whichever one has the newest best.pt.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CANDIDATES = [
    ROOT / "runs" / "duck" / "train",
    ROOT / "runs" / "detect" / "runs" / "duck" / "train",
    ROOT / "runs" / "detect" / "duck" / "train",
]


def find_run_dir() -> Path:
    found = [c for c in CANDIDATES if (c / "weights" / "best.pt").exists()]
    if not found:
        found = [p.parent.parent for p in ROOT.glob("runs/**/weights/best.pt")]
    if not found:
        raise SystemExit("No trained model found (best.pt). Run: python train.py")
    return max(found, key=lambda d: (d / "weights" / "best.pt").stat().st_mtime)
