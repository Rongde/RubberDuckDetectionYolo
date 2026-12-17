"""
Step 1c - Split labeled images into train / val in the YOLO folder layout.

Input (from auto_label.py, or an export from Label Studio / Roboflow in "YOLO" format):
    data/labeled/images/*.jpg
    data/labeled/labels/*.txt      one line per box: "0 cx cy w h" (normalized)

An image without a .txt is used as a background image (empty label) ONLY if it is
a no-duck photo from data/negatives. A duck photo without a box is left out,
because an empty label would teach the model "no duck here".

Output (rebuilt from scratch every run):
    data/duck/images/{train,val}/
    data/duck/labels/{train,val}/
"""
import argparse
import random
import shutil
from pathlib import Path

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", default="data/labeled")
    parser.add_argument("--dst", default="data/duck")
    parser.add_argument("--negatives", default="data/negatives")
    parser.add_argument("--val", type=float, default=0.2, help="validation fraction")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    src, dst = Path(args.src), Path(args.dst)
    neg_names = {p.name for p in Path(args.negatives).glob("*")} if Path(args.negatives).exists() else set()

    images, skipped = [], []
    for p in sorted((src / "images").iterdir()):
        if p.suffix.lower() not in IMG_EXT:
            continue
        has_label = (src / "labels" / f"{p.stem}.txt").exists()
        if has_label or p.name in neg_names:
            images.append(p)
        else:
            skipped.append(p.name)
    if not images:
        raise SystemExit(f"No usable images in {src / 'images'}")

    # Rebuild the dataset so nothing from an earlier split is left behind
    shutil.rmtree(dst, ignore_errors=True)
    for cache in Path(dst.parent).glob(f"{dst.name}*.cache"):
        cache.unlink()

    random.Random(args.seed).shuffle(images)
    n_val = max(1, int(len(images) * args.val))
    splits = {"val": images[:n_val], "train": images[n_val:]}

    for split, files in splits.items():
        (dst / "images" / split).mkdir(parents=True, exist_ok=True)
        (dst / "labels" / split).mkdir(parents=True, exist_ok=True)
        n_bg = 0
        for img in files:
            shutil.copy2(img, dst / "images" / split / img.name)
            label = src / "labels" / f"{img.stem}.txt"
            target = dst / "labels" / split / f"{img.stem}.txt"
            if label.exists():
                shutil.copy2(label, target)
            else:
                target.write_text("")  # background image (no duck)
                n_bg += 1
        print(f"{split}: {len(files)} images ({len(files) - n_bg} with duck, {n_bg} background)")

    if skipped:
        print(f"Left out {len(skipped)} duck photos with no box. Run auto_label.py --manual to box them.")


if __name__ == "__main__":
    main()
