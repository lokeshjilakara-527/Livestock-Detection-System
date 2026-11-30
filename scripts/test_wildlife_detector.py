
from pathlib import Path
from ultralytics import YOLO
import cv2

# Pretrained YOLO model; downloads weights if needed.
model = YOLO("yolo11n.pt")

image_path = Path(
    r"C:\Users\lokes\Downloads\Wildlife\animals\animals\boar"
)

# Automatically select the first image in the boar folder.
if image_path.is_dir():
    images = sorted(image_path.glob("*.jpg"))
    if not images:
        raise FileNotFoundError(f"No JPG images found in {image_path}")
    image_path = images[0]

if not image_path.is_file():
    raise FileNotFoundError(f"Image not found: {image_path}")

print(f"Testing image: {image_path}")

results = model.predict(
    source=str(image_path),
    imgsz=640,
    conf=0.20,
    verbose=False,
)

result = results[0]
annotated = result.plot()

output_dir = Path("outputs/wildlife")
output_dir.mkdir(parents=True, exist_ok=True)
output_path = output_dir / "wildlife_detection_test.jpg"

if not cv2.imwrite(str(output_path), annotated):
    raise RuntimeError("Could not save the detection image.")

print("\nDetections:")
if result.boxes is None or len(result.boxes) == 0:
    print("No objects detected.")
else:
    for box in result.boxes:
        class_id = int(box.cls.item())
        confidence = float(box.conf.item())
        name = model.names[class_id]
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

        print(
            f"{name}: {confidence:.2%} "
            f"box=({x1}, {y1}, {x2}, {y2})"
        )

print(f"\nAnnotated image saved to: {output_path.resolve()}")
