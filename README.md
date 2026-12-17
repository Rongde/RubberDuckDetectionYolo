# Rubber Duck Detection 🦆

Lightning talk demo: fine-tune YOLO to detect the company rubber duck.

## Setup
```
pip install -r requirements.txt
```

## Workflow (≈ one evening)

| Step | Command | Output → slide |
|---|---|---|
| 0. Pretrained baseline | `python step0_pretrained.py --source data/raw/<photo>.jpg` | `slides/step0.jpg` → slide 4 |
| 1a. Collect photos | `python capture_photos.py` (60–100 with duck) and `python capture_photos.py --out data/negatives` (10–20 without) | photo wall → slide 5 |
| 1b. Label (auto) | `python auto_label.py`, then `python auto_label.py --review` to check every box | `data/labeled/` + `preview/` → slide 5 |
| 1b. Label (by hand, alternative) | Label Studio / Roboflow, one class `rubber_duck`, export **YOLO** format to `data/labeled/images` + `data/labeled/labels` | annotation screenshot → slide 5 |
| 1c. Split | `python split_dataset.py` | `data/duck/` |
| 2. Train | `python train.py` (CPU: try `--epochs 30`) | `runs/duck/train/weights/best.pt`, `results.png` → slide 6 |
| 2b. Snapshots | `python epoch_snapshots.py --image data/raw/<photo>.jpg` | `slides/epoch_snapshots.jpg` → slide 6 |
| 3. Live demo | `python live_demo.py` | slide 7 |

## Auto-labeling notes
- YOLO-World finds objects from a text prompt ("rubber duck"), no training needed. It is too slow for the live demo, but good enough to draw boxes for training data.
- First run downloads `yolov8s-worldv2.pt` and the CLIP text encoder (internet needed once).
- Photos where it found nothing are listed in `data/labeled/missed.txt`: delete them, label them by hand, or rerun with `--conf 0.15`.
- Default is one box per photo. If some photos have several ducks, use `--max-boxes 3`.

## Live demo keys
`P` pretrained ↔ duck model · `+/-` confidence · `R` record backup video · `F` fullscreen · `Q` quit

## Before Friday
- Take ~15 photos **in the presentation room** and retrain.
- Record a backup video with `R`.
- Test with the projector's camera / your laptop camera (`--cam 1` if needed).
- Use one photo for both slide 2 (before/after) and slide 6 (snapshots).
