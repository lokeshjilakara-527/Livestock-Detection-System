
from pathlib import Path
import csv
import cv2
from ultralytics import YOLO

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    PROJECT_DIR
    / "runs"
    / "combined_livestock_wildlife_v8-2"
    / "weights"
    / "best.pt"
)

INPUT_DIR = (
    PROJECT_DIR
    / "outputs"
    / "combined_identity_test"
    / "whole_body"
    / "reference_images"
)

OUTPUT_DIR = (
    PROJECT_DIR
    / "outputs"
    / "combined_identity_test"
    / "whole_body"
)

PREVIEW_DIR = OUTPUT_DIR / "detection_previews"
CROP_DIR = OUTPUT_DIR / "detected_crops"
REPORT_DIR = (
    PROJECT_DIR
    / "outputs"
    / "combined_identity_test"
    / "reports"
)

CONFIDENCE = 0.40
IMAGE_SIZE = 640

DOMESTIC_CLASSES = {
    "Buffalo", "Camel", "Cow", "Goat", "Sheep"
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

# --------------------------------------------------
# VALIDATION
# --------------------------------------------------

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"YOLO model not found: {MODEL_PATH}"
    )

if not INPUT_DIR.exists():
    raise FileNotFoundError(
        f"Reference image folder not found: {INPUT_DIR}"
    )

PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
CROP_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

print("Loading combined livestock/wildlife YOLO model...")

model = YOLO(str(MODEL_PATH))

print("Model classes:", model.names)

# --------------------------------------------------
# COLLECT INPUT IMAGES
# --------------------------------------------------

image_paths = sorted(
    path
    for path in INPUT_DIR.rglob("*")
    if path.is_file()
    and path.suffix.lower() in IMAGE_EXTENSIONS
)

print("\nTotal reference images:", len(image_paths))

if not image_paths:
    raise RuntimeError("No reference images found.")

rows = []

total_detections = 0
total_crops = 0
failed_images = 0

# --------------------------------------------------
# DETECTION
# --------------------------------------------------

for image_number, image_path in enumerate(image_paths, start=1):

    animal_id = image_path.parent.name
    image_name = image_path.stem

    print(
        f"\n[{image_number}/{len(image_paths)}] "
        f"{animal_id}/{image_path.name}"
    )

    image = cv2.imread(str(image_path))

    if image is None:
        print("[ERROR] Could not read image.")
        failed_images += 1
        continue

    try:
        result = model.predict(
            source=image,
            imgsz=IMAGE_SIZE,
            conf=CONFIDENCE,
            verbose=False,
        )[0]

        annotated = result.plot()

        preview_folder = PREVIEW_DIR / animal_id
        crop_folder = CROP_DIR / animal_id

        preview_folder.mkdir(parents=True, exist_ok=True)
        crop_folder.mkdir(parents=True, exist_ok=True)

        preview_path = (
            preview_folder / f"{image_name}_detected.jpg"
        )

        cv2.imwrite(str(preview_path), annotated)

        image_height, image_width = image.shape[:2]

        detection_number = 0

        if result.boxes is not None:

            for box in result.boxes:

                class_id = int(box.cls[0].item())
                class_name = str(model.names[class_id])
                confidence = float(box.conf[0].item())

                # Only domestic livestock crops are used
                # for the whole-body identity experiment.
                if class_name not in DOMESTIC_CLASSES:
                    continue

                x1, y1, x2, y2 = map(
                    int,
                    box.xyxy[0].tolist()
                )

                x1 = max(0, min(x1, image_width))
                x2 = max(0, min(x2, image_width))
                y1 = max(0, min(y1, image_height))
                y2 = max(0, min(y2, image_height))

                crop = image[y1:y2, x1:x2]

                if crop.size == 0:
                    continue

                if crop.shape[0] < 20 or crop.shape[1] < 20:
                    print("[SKIPPED] Very small detection.")
                    continue

                detection_number += 1
                total_detections += 1

                crop_name = (
                    f"{image_name}_"
                    f"{detection_number:02d}_"
                    f"{class_name}_"
                    f"{confidence:.2f}.jpg"
                )

                crop_path = crop_folder / crop_name

                cv2.imwrite(str(crop_path), crop)

                total_crops += 1

                rows.append({
                    "animal_id_folder": animal_id,
                    "source_image": image_path.name,
                    "detection_number": detection_number,
                    "detected_class": class_name,
                    "confidence": round(confidence, 5),
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                    "crop_width": crop.shape[1],
                    "crop_height": crop.shape[0],
                    "crop_path": str(crop_path),
                    "preview_path": str(preview_path),
                })

                print(
                    f"  [CROP] {class_name} "
                    f"| Confidence: {confidence:.2%} "
                    f"| Size: {crop.shape[1]}x{crop.shape[0]}"
                )

        if detection_number == 0:
            print("[NO DOMESTIC ANIMAL DETECTED]")

    except Exception as error:
        print("[ERROR]", error)
        failed_images += 1

# --------------------------------------------------
# SAVE CSV REPORT
# --------------------------------------------------

report_path = (
    REPORT_DIR / "whole_body_detection_report.csv"
)

fieldnames = [
    "animal_id_folder",
    "source_image",
    "detection_number",
    "detected_class",
    "confidence",
    "x1",
    "y1",
    "x2",
    "y2",
    "crop_width",
    "crop_height",
    "crop_path",
    "preview_path",
]

with open(
    report_path,
    "w",
    newline="",
    encoding="utf-8"
) as csv_file:

    writer = csv.DictWriter(
        csv_file,
        fieldnames=fieldnames
    )

    writer.writeheader()
    writer.writerows(rows)

# --------------------------------------------------
# SUMMARY
# --------------------------------------------------

print("\n========== WHOLE-BODY EXPERIMENT ==========")

print("Images processed:", len(image_paths))
print("Images failed:", failed_images)
print("Domestic detections:", total_detections)
print("Crops saved:", total_crops)

print("\nDetection previews:")
print(PREVIEW_DIR)

print("\nAnimal crops:")
print(CROP_DIR)

print("\nCSV report:")
print(report_path)

print("\nOriginal registrations were not modified.")
print("Original embeddings were not modified.")
print("Database records were not modified.")
print("Model weights were not modified.")
