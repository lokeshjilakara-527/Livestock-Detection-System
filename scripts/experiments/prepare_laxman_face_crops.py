
import cv2
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent

SOURCE_DIR = (
    ROOT / "outputs" / "combined_identity_test"
    / "whole_body" / "reference_images" / "COW369"
)

OUTPUT_DIR = (
    ROOT / "outputs" / "combined_identity_test"
    / "face_muzzle" / "manual_verified" / "COW369"
)

CROP_DIR = OUTPUT_DIR / "crops"
PREVIEW_DIR = OUTPUT_DIR / "previews"

# Protect existing experimental data.
if OUTPUT_DIR.exists() and any(OUTPUT_DIR.iterdir()):
    raise FileExistsError(
        f"Output folder already contains files: {OUTPUT_DIR}"
    )

CROP_DIR.mkdir(parents=True, exist_ok=True)
PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

image_names = [
    "ref_00.jpg",
    "ref_01.jpg",
    "ref_02.jpg",
    "ref_03.jpg",
    "ref_04.jpg",
    "ref_05.jpg"
]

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

    print(f"\nSelect Laxman's head/face in {image_name}")
    print("Include forehead, both eyes, ears and muzzle.")
    print("Avoid excessive background.")
    print("Press ENTER to save or C to cancel.")

    x, y, w, h = cv2.selectROI(
        "Laxman - Select Head/Face",
        image,
        showCrosshair=True,
        fromCenter=False
    )

    cv2.destroyAllWindows()

    if w == 0 or h == 0:
        print(f"Selection cancelled: {image_name}")
        continue

    crop = image[y:y+h, x:x+w]

    crop_name = image_path.stem + "_Laxman_face.jpg"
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
        raise RuntimeError(f"Could not save crop: {crop_path}")

    if not cv2.imwrite(str(preview_path), preview):
        raise RuntimeError(f"Could not save preview: {preview_path}")

    manifest_rows.append({
        "source_image": image_name,
        "animal_id": "COW369",
        "animal_name": "Laxman",
        "verified_species": "Cow",
        "crop_type": "manual_head_face",
        "x": x,
        "y": y,
        "width": w,
        "height": h,
        "crop_file": crop_name
    })

    print(f"Saved: {crop_path}")

fields = [
    "source_image", "animal_id", "animal_name",
    "verified_species", "crop_type", "x", "y",
    "width", "height", "crop_file"
]

manifest_path = OUTPUT_DIR / "laxman_face_manifest.csv"

with open(manifest_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(manifest_rows)

print(f"\nCompleted. Crops saved: {len(manifest_rows)}")
print(f"Output folder: {OUTPUT_DIR}")
