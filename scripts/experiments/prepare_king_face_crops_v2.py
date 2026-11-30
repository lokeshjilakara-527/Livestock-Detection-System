

from pathlib import Path
import cv2
import csv

ROOT = Path(__file__).resolve().parent

SOURCE_DIR = (
    ROOT / "outputs" / "combined_identity_test" / "whole_body"
    / "manual_verified" / "SHEEP001"
    / "manual_crop_20261104_203547" / "crops"
)

OUT_DIR = (
    ROOT / "outputs" / "combined_identity_test" / "face_muzzle"
    / "manual_verified" / "SHEEP001" / "crops"
)

PREVIEW_DIR = OUT_DIR.parent / "previews"

OUT_DIR.mkdir(parents=True, exist_ok=True)
PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

if not SOURCE_DIR.exists():
    raise FileNotFoundError(f"Source folder not found: {SOURCE_DIR}")

sources = sorted(SOURCE_DIR.glob("ref_*_SHEEP001.jpg"))

if not sources:
    raise FileNotFoundError("No manually verified sheep source crops found.")

saved = 0
skipped = 0

for source in sources:
    ref_name = source.stem.replace("_SHEEP001", "")

    out_file = OUT_DIR / f"{ref_name}_SHEEP001_face_v2.jpg"
    preview_file = PREVIEW_DIR / f"{ref_name}_SHEEP001_face_v2_preview.jpg"
    manifest = OUT_DIR.parent / f"{ref_name}_face_v2_manifest.csv"

    # Preserve existing files.
    if out_file.exists():
        print(f"SKIPPING {ref_name}: face crop already exists.")
        skipped += 1
        continue

    # Do not overwrite incomplete previous outputs.
    if preview_file.exists() or manifest.exists():
        print(f"STOP: Related output already exists for {ref_name}.")
        print("Inspect those files before continuing.")
        break

    image = cv2.imread(str(source))
    if image is None:
        print(f"Could not read: {source.name}")
        continue

    print(f"\nSelect Sheep_1's face in {source.name}")
    print("Include the green forehead marking, visible eye,")
    print("ear and muzzle. Avoid neighbouring sheep.")
    print("For side views, one visible eye is acceptable.")
    print("Press ENTER/SPACE to save; C to cancel.")

    roi = cv2.selectROI(
        f"SHEEP001 face - {ref_name}",
        image,
        showCrosshair=True,
        fromCenter=False
    )
    cv2.destroyAllWindows()

    x, y, w, h = map(int, roi)

    if w <= 0 or h <= 0:
        print(f"Selection cancelled at {ref_name}.")
        break

    crop = image[y:y+h, x:x+w]

    if crop.size == 0:
        print("Empty crop. Stopping.")
        break

    preview = image.copy()
    cv2.rectangle(
        preview, (x, y), (x+w, y+h), (0, 255, 0), 3
    )

    if not cv2.imwrite(str(out_file), crop):
        raise RuntimeError(f"Could not save {out_file}")

    if not cv2.imwrite(str(preview_file), preview):
        raise RuntimeError(f"Could not save {preview_file}")

    with manifest.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "animal_id", "animal_name", "source_image",
                "face_crop", "x", "y", "width", "height",
                "manual_label"
            ]
        )
        writer.writeheader()
        writer.writerow({
            "animal_id": "SHEEP001",
            "animal_name": "Sheep_1",
            "source_image": source.name,
            "face_crop": out_file.name,
            "x": x,
            "y": y,
            "width": w,
            "height": h,
            "manual_label": "Sheep"
        })

    print(f"Saved: {out_file.name}")
    saved += 1

print("\n========== SUMMARY ==========")
print(f"New face crops saved: {saved}")
print(f"Existing crops skipped: {skipped}")
print("Original registrations and embeddings were not modified.")
