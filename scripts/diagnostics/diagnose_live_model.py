"""Diagnose LiveStock YOLO class predictions and bounding boxes on one image.

Run from the LiveStock project root:
    python diagnose_live_model.py cow_test_frame.jpg
"""
from pathlib import Path
import sys
import cv2
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "runs" / "combined_livestock_wildlife_v8-2" / "weights" / "best.pt"
OUT_DIR = ROOT / "outputs" / "diagnostics"


def main():
    if len(sys.argv) < 2:
        print("Usage: python diagnose_live_model.py <image_path>")
        raise SystemExit(2)

    image_path = Path(sys.argv[1]).expanduser()
    if not image_path.is_absolute():
        image_path = (Path.cwd() / image_path).resolve()
    if not image_path.is_file():
        print(f"Image not found: {image_path}")
        raise SystemExit(2)
    if not MODEL_PATH.is_file():
        print(f"YOLO model not found: {MODEL_PATH}")
        print("Check the model path in live_combined_detection.py.")
        raise SystemExit(2)

    image = cv2.imread(str(image_path))
    if image is None:
        print(f"OpenCV could not read: {image_path}")
        raise SystemExit(2)

    print(f"Image: {image_path}")
    print(f"Image dimensions: {image.shape[1]}x{image.shape[0]}")
    print(f"Model: {MODEL_PATH}")
    model = YOLO(str(MODEL_PATH))
    print(f"Model class names: {model.names}")

    result = model.predict(image, imgsz=640, conf=0.10, iou=0.50, verbose=False)[0]
    annotated = image.copy()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    crop_dir = OUT_DIR / f"{image_path.stem}_crops"
    crop_dir.mkdir(parents=True, exist_ok=True)

    if result.boxes is None or len(result.boxes) == 0:
        print("No detections at confidence 0.10.")
    else:
        height, width = image.shape[:2]
        for index, box in enumerate(result.boxes):
            class_id = int(box.cls.item())
            confidence = float(box.conf.item())
            name = str(model.names[class_id])
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            x1, x2 = max(0, min(x1, width - 1)), max(0, min(x2, width))
            y1, y2 = max(0, min(y1, height - 1)), max(0, min(y2, height))
            box_w, box_h = max(0, x2 - x1), max(0, y2 - y1)
            area_pct = (box_w * box_h) / (width * height) * 100
            print(
                f"#{index + 1}: class={name!r}, confidence={confidence:.3f}, "
                f"box=({x1},{y1},{x2},{y2}), size={box_w}x{box_h}, "
                f"frame_area={area_pct:.1f}%"
            )
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 220, 0), 3)
            label = f"{name} {confidence:.0%}"
            cv2.putText(annotated, label, (x1, max(25, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 0), 2, cv2.LINE_AA)
            crop = image[y1:y2, x1:x2]
            if crop.size:
                crop_path = crop_dir / f"detection_{index + 1}_{name}.jpg"
                cv2.imwrite(str(crop_path), crop)
                print(f"    crop saved: {crop_path}")

    output_path = OUT_DIR / f"{image_path.stem}_diagnostic.jpg"
    cv2.imwrite(str(output_path), annotated)
    print(f"Annotated result saved: {output_path}")
    print("Interpretation: class names come from the trained YOLO model; boxes are its predicted animal regions.")


if __name__ == "__main__":
    main()
