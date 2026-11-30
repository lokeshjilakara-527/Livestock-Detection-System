
import cv2
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent

SOURCE_DIR = (
    ROOT / "outputs" / "combined_identity_test"
    / "whole_body" / "reference_images" / "COW002"
)

OUTPUT_DIR = (
    ROOT / "outputs" / "combined_identity_test"
    / "face_muzzle" / "manual_verified" / "COW002"
)

CROP_DIR = OUTPUT_DIR / "crops"
PREVIEW_DIR = OUTPUT_DIR / "previews"

# Stop rather than overwrite previous experimental results.
if OUTPUT_DIR.exists() and any(OUTPUT_DIR.iterdir()):
    raise FileExistsError(
        f"Output folder already contains files: {OUTPUT_DIR}\n"
        "Please inspect the existing files before running again."
    )

CROP_DIR.mkdir(parents=True, exist_ok=True)
PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

image_names = ["ref_13.jpg", "ref_19.jpg"]
manifest_rows = []

for image_name in image_names:
    image_path = SOURCE_DIR / image_name

    if not image_path.exists():
        print(f"Missing image: {image_path}")
        continue

    image = cv2.imread(str(image_path))

    if image is None:
        print(f"Could not read: {image_path}")
        continue

    print(f"\nSelect King's head/face in {image_name}")
    print("Drag a rectangle around the head and press ENTER.")
    print("Press C to cancel the selection.")

    x, y, w, h = cv2.selectROI(
        "King - Select Head/Face",
        image,
        showCrosshair=True,
        fromCenter=False
    )

    cv2.destroyAllWindows()

    if w == 0 or h == 0:
        print(f"Selection cancelled for {image_name}")
        continue

    crop = image[y:y+h, x:x+w]

    crop_name = image_path.stem + "_King_face.jpg"
    crop_path = CROP_DIR / crop_name

    preview = image.copy()
    cv2.rectangle(
        preview,
        (x, y),
        (x + w, y + h),
        (0, 255, 0),
        3
    )

    preview_path = PREVIEW_DIR / (
        image_path.stem + "_selection.jpg"
    )

    if not cv2.imwrite(str(crop_path), crop):
        raise RuntimeError(f"Failed to save crop: {crop_path}")

    if not cv2.imwrite(str(preview_path), preview):
        raise RuntimeError(f"Failed to save preview: {preview_path}")

    manifest_rows.append({
        "source_image": image_name,
        "animal_id": "COW002",
        "animal_name": "King",
        "verified_species": "Cow",
        "crop_type": "manual_head_face",
        "x": x,
        "y": y,
        "width": w,
        "height": h,
        "crop_file": crop_name
    })

    print(f"Saved: {crop_path}")

manifest_path = OUTPUT_DIR / "king_face_manifest.csv"

with open(manifest_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=manifest_rows[0].keys()
        if manifest_rows else [
            "source_image", "animal_id", "animal_name",
            "verified_species", "crop_type", "x", "y",
            "width", "height", "crop_file"
        ]
    )
    writer.writeheader()
    writer.writerows(manifest_rows)

print("\nKing face-crop preparation completed.")
print(f"Successfully saved: {len(manifest_rows)} crops")
print(f"Output folder: {OUTPUT_DIR}")
