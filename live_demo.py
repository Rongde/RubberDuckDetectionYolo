"""
Step 3 - LIVE DEMO: Rubber Duck Detection.

Usage:
    python live_demo.py
    python live_demo.py --model runs/duck/train/weights/best.pt --cam 1

Keys (useful on stage):
    P      switch between pretrained COCO model and our duck model (before / after)
    + / -  raise / lower confidence threshold
    R      start / stop recording to recordings/  (record a backup video before Friday!)
    F      fullscreen on/off
    Q      quit
"""
import argparse
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

from run_paths import find_run_dir

DUCK_YELLOW = (0, 215, 255)  # BGR


def draw(frame, result, color):
    """Draw boxes ourselves: bigger, thicker, readable from the back of the room."""
    for box in result.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        text = f"{result.names[int(box.cls)]} {float(box.conf):.2f}"
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 4)
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)
        cv2.rectangle(frame, (x1, max(0, y1 - th - 16)), (x1 + tw + 12, y1), color, -1)
        cv2.putText(frame, text, (x1 + 6, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
    return frame


def hud(frame, mode, conf, fps, n, recording):
    lines = [
        f"Model: {mode}",
        f"conf >= {conf:.2f}   FPS: {fps:.0f}   ducks: {n}",
    ]
    cv2.rectangle(frame, (0, 0), (520, 80), (0, 0, 0), -1)
    for i, line in enumerate(lines):
        cv2.putText(frame, line, (12, 30 + i * 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    if recording:
        cv2.circle(frame, (frame.shape[1] - 30, 30), 12, (0, 0, 255), -1)
    return frame


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=None, help="default: best.pt of the latest training run")
    parser.add_argument("--pretrained", default="yolo11n.pt")
    parser.add_argument("--cam", type=int, default=0)
    parser.add_argument("--conf", type=float, default=0.5)
    args = parser.parse_args()

    if args.model is None:
        args.model = str(find_run_dir() / "weights" / "best.pt")
    print(f"Duck model: {args.model}")
    duck_model = YOLO(args.model)
    coco_model = YOLO(args.pretrained)
    use_duck = True
    conf = args.conf

    cap = cv2.VideoCapture(args.cam, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    if not cap.isOpened():
        raise RuntimeError("Cannot open webcam")

    # Warm up so the first frame on stage isn't slow
    ok, frame = cap.read()
    if ok:
        duck_model(frame, verbose=False)
        coco_model(frame, verbose=False)

    window = "Rubber Duck Detection"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    fullscreen = False
    writer = None
    fps, last = 0.0, time.time()

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        model = duck_model if use_duck else coco_model
        result = model(frame, conf=conf, verbose=False)[0]
        color = DUCK_YELLOW if use_duck else (200, 200, 200)
        frame = draw(frame, result, color)

        now = time.time()
        fps = 0.9 * fps + 0.1 * (1.0 / max(now - last, 1e-6))
        last = now
        mode = "Our duck model (fine-tuned)" if use_duck else "Pretrained COCO (no duck class)"
        frame = hud(frame, mode, conf, fps, len(result.boxes), writer is not None)

        if writer is not None:
            writer.write(frame)
        cv2.imshow(window, frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("p"):
            use_duck = not use_duck
        elif key in (ord("+"), ord("=")):
            conf = min(0.95, conf + 0.05)
        elif key == ord("-"):
            conf = max(0.05, conf - 0.05)
        elif key == ord("f"):
            fullscreen = not fullscreen
            cv2.setWindowProperty(window, cv2.WND_PROP_FULLSCREEN,
                                  cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)
        elif key == ord("r"):
            if writer is None:
                Path("recordings").mkdir(exist_ok=True)
                path = f"recordings/demo_{time.strftime('%H%M%S')}.mp4"
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 20, (w, h))
                print(f"Recording -> {path}")
            else:
                writer.release()
                writer = None
                print("Recording stopped")

    if writer is not None:
        writer.release()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
