"""
Step 0 - What does an off-the-shelf YOLO think our duck is?

COCO (the dataset YOLO is pretrained on) has 80 classes and no "duck".
Expect "bird", "sports ball", "teddy bear"... or nothing at all. That is the joke
for slide 4, and the reason we fine-tune.

Usage:
    python step0_pretrained.py --source data/raw/duck_xxx.jpg   # one photo -> saves slides/step0.jpg
    python step0_pretrained.py --source 0                       # live webcam
"""
import argparse
from pathlib import Path

import cv2
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="0", help="image path or webcam index")
    parser.add_argument("--model", default="yolo11n.pt", help="pretrained COCO model")
    parser.add_argument("--conf", type=float, default=0.10,
                        help="low threshold on purpose, so we see its wild guesses")
    args = parser.parse_args()

    model = YOLO(args.model)

    if args.source.isdigit():
        cap = cv2.VideoCapture(int(args.source), cv2.CAP_DSHOW)
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            annotated = model(frame, conf=args.conf, verbose=False)[0].plot()
            cv2.imshow("Step 0 - pretrained YOLO (no duck class)", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        cap.release()
        cv2.destroyAllWindows()
        return

    result = model(args.source, conf=args.conf, verbose=False)[0]
    for box in result.boxes:
        print(f"{result.names[int(box.cls)]:>15s}  {float(box.conf):.2f}")
    if len(result.boxes) == 0:
        print("Nothing detected - the model has no idea what this is.")

    out = Path("slides")
    out.mkdir(exist_ok=True)
    cv2.imwrite(str(out / "step0.jpg"), result.plot())
    print(f"Saved {out / 'step0.jpg'}")


if __name__ == "__main__":
    main()
