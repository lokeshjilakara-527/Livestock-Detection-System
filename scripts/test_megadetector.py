
from pathlib import Path
from PytorchWildlife.models import detection as pw_detection

dataset_dir = Path(r"C:\Users\lokes\Downloads\Wildlife\animals\animals")

# Load the animal detector once
detector = pw_detection.MegaDetectorV6(
    version="MDV6-yolov10-c",
    device="cuda"
)

# Find all species folders automatically
species_folders = sorted(
    folder for folder in dataset_dir.iterdir()
    if folder.is_dir()
)

print(f"Found {len(species_folders)} species folders.")

total_images = 0
total_detections = 0

for folder in species_folders:
    images = (
        list(folder.glob("*.jpg"))
        + list(folder.glob("*.jpeg"))
        + list(folder.glob("*.png"))
        + list(folder.glob("*.JPG"))
    )

    if not images:
        continue

    # Test the first image in each species folder
    image_path = images[0]

    try:
        result = detector.single_image_detection(
            str(image_path),
            det_conf_thres=0.10
        )

        detections = result["detections"]
        count = len(detections)

        total_images += 1
        total_detections += count

        print(
            f"{folder.name:20} | "
            f"Detections: {count:2} | "
            f"Confidence: {detections.confidence}"
        )

    except Exception as error:
        print(f"{folder.name}: ERROR - {error}")

print("\n--- SUMMARY ---")
print("Images tested:", total_images)
print("Total animal/person detections:", total_detections)
print("Note: detections are not species identifications.")
