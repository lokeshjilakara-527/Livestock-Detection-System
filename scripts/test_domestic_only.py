r"""Livestock detector only. No MegaDetector, no wildlife classifier.

python scripts\test_domestic_only.py 0
python scripts\test_domestic_only.py 0 --conf 0.25
python scripts\test_domestic_only.py "C:\path\to\video.mp4"
"""
import argparse
import sys
from pathlib import Path

import cv2
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
CANDIDATES = [
    Path(r"C:\Users\lokes\Downloads\runs\detect\runs\livestock_partial_v2\weights\best.pt"),
    ROOT / "models" / "detection" / "livestock_5class.pt",
    ROOT / "runs" / "livestock_yolo11n" / "weights" / "best.pt",
]

ap = argparse.ArgumentParser()
ap.add_argument("source", nargs="?", default="0")
ap.add_argument("--conf", type=float, default=0.25)
ap.add_argument("--imgsz", type=int, default=640)
ap.add_argument("--weights")
args = ap.parse_args()

path = next((p for p in ([Path(args.weights)] if args.weights else []) + CANDIDATES if p.is_file()), None)
if path is None:
    sys.exit("No livestock weights found")
model = YOLO(str(path))
print("Weights:", path)
print("Classes:", model.names)

src = int(args.source) if args.source.isdigit() else args.source
cap = cv2.VideoCapture(src, cv2.CAP_DSHOW) if isinstance(src, int) else cv2.VideoCapture(src)
if not cap.isOpened():
    sys.exit("Could not open source")
cv2.namedWindow("domestic only", cv2.WINDOW_NORMAL)
n = 0
while True:
    ok, frame = cap.read()
    if not ok:
        break
    res = model.predict(frame, conf=args.conf, imgsz=args.imgsz, device=0, verbose=False)[0]
    for b in res.boxes:
        x1, y1, x2, y2 = [int(v) for v in b.xyxy[0].tolist()]
        label = f"{res.names[int(b.cls[0])]} {float(b.conf[0]):.0%}"
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 0), 2)
        cv2.putText(frame, label, (x1, max(y1 - 6, 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 255, 0), 2, cv2.LINE_AA)
        if n % 30 == 0:
            print(label)
    cv2.putText(frame, f"conf>={args.conf}  boxes: {len(res.boxes)}  (q = quit)", (8, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imshow("domestic only", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
    n += 1
cap.release()
cv2.destroyAllWindows()