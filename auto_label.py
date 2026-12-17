"""
Step 1b - Label the duck photos: YOLO-World draws the boxes, you fix the misses.

YOLO-World is an "open vocabulary" detector: you give it words ("rubber duck")
instead of training it. We use it as the teacher that draws boxes, then train
our small, fast yolo11n as the student. ("A big model labels data for a small model.")

Usage, in this order:
    python auto_label.py --conf 0.1      # 1. auto-label data/raw (+ data/negatives)
    python auto_label.py --review        # 2. check the auto boxes, reject bad ones
    python auto_label.py --manual        # 3. draw boxes yourself on the photos it missed

Output (ready for split_dataset.py):
    data/labeled/images/*.jpg     ONLY photos that have a box, plus the no-duck background photos
    data/labeled/labels/*.txt     "0 cx cy w h" normalized, class 0 = rubber_duck
    data/labeled/preview/*.jpg    the auto boxes drawn, to check quickly
    data/labeled/missed.txt       duck photos still without a box (NOT used for training)

A duck photo with no box is never sent to training: it would teach the model
"there is no duck here" when there is.

Review keys (--review):   SPACE/ENTER keep · X reject · B back · Q quit
Manual keys (--manual):   drag a box with the mouse, then ENTER/SPACE to save it
                          C = skip this photo (no clear duck) · ESC = stop for now
"""
import argparse
import shutil
from pathlib import Path

import cv2

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
# Several phrasings of the same thing find more ducks; all map to class 0.
PROMPTS = ["rubber duck", "yellow toy duck", "duck toy", "yellow duck"]


def yolo_line(xyxy, w, h):
    x1, y1, x2, y2 = xyxy
    cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
    bw, bh = (x2 - x1) / w, (y2 - y1) / h
    return f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"


def draw(img, boxes):
    out = img.copy()
    for (x1, y1, x2, y2), conf in boxes:
        x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 215, 255), 4)
        cv2.putText(out, f"rubber_duck {conf:.2f}", (x1, max(30, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 215, 255), 2)
    return out


def label(args):
    from ultralytics import YOLOWorld

    model = YOLOWorld(args.model)
    model.set_classes(PROMPTS)

    out = Path(args.out)
    # Start clean so photos from an earlier run don't linger
    for sub in ("images", "labels", "preview"):
        shutil.rmtree(out / sub, ignore_errors=True)
        (out / sub).mkdir(parents=True, exist_ok=True)

    missed = []
    photos = sorted(p for p in Path(args.src).iterdir() if p.suffix.lower() in IMG_EXT)
    for i, img_path in enumerate(photos, 1):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        result = model.predict(img, conf=args.conf, iou=0.5, verbose=False)[0]

        boxes = [(b.xyxy[0].tolist(), float(b.conf)) for b in result.boxes]
        boxes.sort(key=lambda b: b[1], reverse=True)
        boxes = boxes[: args.max_boxes]

        if boxes:
            shutil.copy2(img_path, out / "images" / img_path.name)
            lines = [yolo_line(xyxy, w, h) for xyxy, _ in boxes]
            (out / "labels" / f"{img_path.stem}.txt").write_text("\n".join(lines) + "\n")
            cv2.imwrite(str(out / "preview" / img_path.name), draw(img, boxes))
            print(f"[{i}/{len(photos)}] {img_path.name}: {len(boxes)} box(es)  best {boxes[0][1]:.2f}")
        else:
            missed.append(img_path.name)
            print(f"[{i}/{len(photos)}] {img_path.name}: <- MISSED")

    # Photos without the duck: background images, no label file
    neg_dir = Path(args.negatives)
    n_neg = 0
    if neg_dir.exists():
        for p in neg_dir.iterdir():
            if p.suffix.lower() in IMG_EXT:
                shutil.copy2(p, out / "images" / p.name)
                n_neg += 1

    (out / "missed.txt").write_text("\n".join(missed))
    print(f"\nAuto-labeled {len(photos) - len(missed)}/{len(photos)} duck photos, {n_neg} background photos.")
    print("Next: python auto_label.py --review")
    if missed:
        print(f"Then: python auto_label.py --manual   ({len(missed)} photos to box by hand)")


def review(args):
    out = Path(args.out)
    labels = sorted((out / "labels").glob("*.txt"))
    if not labels:
        raise SystemExit("Nothing to review. Run auto_label.py first.")

    missed_file = out / "missed.txt"
    missed = [m for m in missed_file.read_text().splitlines() if m] if missed_file.exists() else []
    window = "Review: SPACE keep | X reject | B back | Q quit"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)

    i = 0
    while 0 <= i < len(labels):
        lbl = labels[i]
        img_file = next(iter((out / "images").glob(f"{lbl.stem}.*")), None)
        if not lbl.exists() or img_file is None:
            i += 1
            continue
        preview = out / "preview" / img_file.name
        img = cv2.imread(str(preview if preview.exists() else img_file))
        cv2.putText(img, f"{i + 1}/{len(labels)}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3)
        cv2.imshow(window, img)

        key = cv2.waitKey(0) & 0xFF
        if key in (ord(" "), 13):
            i += 1
        elif key == ord("x"):
            # Wrong box: drop it, and send the photo to the manual queue
            img_file.unlink()
            lbl.unlink()
            preview.unlink(missing_ok=True)
            if img_file.name not in missed:
                missed.append(img_file.name)
            print(f"rejected {img_file.name} -> will be in --manual")
            i += 1
        elif key == ord("b"):
            i = max(0, i - 1)
        elif key == ord("q"):
            break

    cv2.destroyAllWindows()
    missed_file.write_text("\n".join(missed))
    left = len(list((out / "labels").glob("*.txt")))
    print(f"Done. {left} labeled photos kept, {len(missed)} waiting for --manual.")


def manual(args):
    out = Path(args.out)
    missed_file = out / "missed.txt"
    missed = [m for m in missed_file.read_text().splitlines() if m] if missed_file.exists() else []
    if not missed:
        raise SystemExit("No missed photos. Nothing to do.")

    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    window = "Drag a box, ENTER = save | C = skip | ESC = stop"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)

    remaining = list(missed)
    done = skipped = 0
    for k, name in enumerate(missed, 1):
        src = Path(args.src) / name
        img = cv2.imread(str(src))
        if img is None:
            remaining.remove(name)
            continue
        h, w = img.shape[:2]
        shown = img.copy()
        cv2.putText(shown, f"{k}/{len(missed)}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 215, 255), 3)

        x, y, bw, bh = cv2.selectROI(window, shown, showCrosshair=True, fromCenter=False)
        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC: stop, keep the rest for next time
            break
        remaining.remove(name)
        if bw > 5 and bh > 5:
            shutil.copy2(src, out / "images" / name)
            (out / "labels" / f"{src.stem}.txt").write_text(yolo_line((x, y, x + bw, y + bh), w, h) + "\n")
            done += 1
        else:
            skipped += 1  # pressed C or no box: photo is left out of training

    cv2.destroyAllWindows()
    missed_file.write_text("\n".join(remaining))
    total = len(list((out / "labels").glob("*.txt")))
    print(f"Boxed {done}, skipped {skipped}, {len(remaining)} still to do. {total} labeled photos in total.")
    if not remaining:
        print("Next: python split_dataset.py")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", default="data/raw", help="duck photos")
    parser.add_argument("--negatives", default="data/negatives", help="photos without the duck")
    parser.add_argument("--out", default="data/labeled")
    parser.add_argument("--model", default="yolov8s-worldv2.pt")
    parser.add_argument("--conf", type=float, default=0.1)
    parser.add_argument("--max-boxes", type=int, default=1,
                        help="ducks per photo; raise it if some photos have several")
    parser.add_argument("--review", action="store_true", help="check the auto boxes by eye")
    parser.add_argument("--manual", action="store_true", help="draw boxes on the missed photos")
    args = parser.parse_args()

    if args.review:
        review(args)
    elif args.manual:
        manual(args)
    else:
        label(args)


if __name__ == "__main__":
    main()
