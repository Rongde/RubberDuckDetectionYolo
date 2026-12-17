"""
Step 1a - Collect photos of the rubber duck with the webcam.

Usage:
    python capture_photos.py              # saves into data/raw/
    python capture_photos.py --out data/negatives   # photos WITHOUT the duck

Keys:
    SPACE  save the current frame
    B      burst mode on/off (saves one frame every 0.5 s - move the duck around!)
    Q      quit

Tips for good data (this is what makes the demo work):
    - Different angles, distances, backgrounds, lighting
    - Partly hidden duck, duck in a hand, duck at the edge of the frame
    - Take some photos in the room where you will present
    - 60-100 duck photos + 10-20 photos without the duck is plenty
"""
import argparse
import time
from pathlib import Path

import cv2


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data/raw", help="output folder")
    parser.add_argument("--cam", type=int, default=0, help="webcam index")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    count = len(list(out.glob("*.jpg")))

    cap = cv2.VideoCapture(args.cam, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    if not cap.isOpened():
        raise RuntimeError("Cannot open webcam")

    burst = False
    last_save = 0.0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        save = False
        key = cv2.waitKey(1) & 0xFF
        if key == ord(" "):
            save = True
        elif key == ord("b"):
            burst = not burst
        elif key == ord("q"):
            break
        if burst and time.time() - last_save > 0.5:
            save = True

        if save:
            path = out / f"duck_{int(time.time() * 1000)}.jpg"
            cv2.imwrite(str(path), frame)
            count += 1
            last_save = time.time()

        preview = frame.copy()
        status = f"saved: {count}   burst: {'ON' if burst else 'off'}   [SPACE] save  [B] burst  [Q] quit"
        cv2.putText(preview, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.imshow("Capture duck photos", preview)

    cap.release()
    cv2.destroyAllWindows()
    print(f"Done. {count} photos in {out.resolve()}")


if __name__ == "__main__":
    main()
