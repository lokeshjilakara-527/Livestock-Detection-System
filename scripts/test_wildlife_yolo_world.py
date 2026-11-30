
from pathlib import Path
import cv2
from ultralytics import YOLOWorld

# Load an open-vocabulary object detector.
model = YOLOWorld("yolov8s-worldv2.pt")

# Classes to test on your wildlife images.
wildlife_classes = [
    "wild boar",
    "deer",
    "fox",
    "wolf",
    "lion",
    "tiger",
    "leopard",
    "bear",
    "monkey",
    "jackal",
]

model.set_classes(wildlife_classes)

# Test the same boar image used earlier.
image_path = Path(
    r"C:\Users\lokes\Downloads\Wildlife\animals\animals\boar"
)

if image_path.is_dir():
    images = sorted(image_path.glob("*.jpg"))
    if not images:
        raise FileNotFoundError(f"No JPG images found in {image_path}")
    image_path = images[0]

if not image_path.is_file():
    raise FileNotFoundError(f"Image not found: {image_path}")

print(f"Testing: {image_path}")

results = model.predict(
    source=str(image_path),
    imgsz=640,
    conf=0.15,
    verbose=False,
)

result = results[0]
annotated = result.plot()

output_dir = Path("outputs/wildlife")
output_dir.mkdir(parents=True, exist_ok=True)
output_path = output_dir / "yolo_world_boar_test.jpg"

if not cv2.imwrite(str(output_path), annotated):
    raise RuntimeError("Failed to save annotated image.")

print("\nDetections:")
if result.boxes is None or len(result.boxes) == 0:
    print("No objects detected.")
else:
    for box in result.boxes:
        class_id = int(box.cls.item())
        confidence = float(box.conf.item())
        name = model.names[class_id]
        coords = map(int, box.xyxy[0].tolist())
        print(f"{name}: {confidence:.2%}, box={tuple(coords)}")

print(f"\nAnnotated image saved to: {output_path.resolve()}")
