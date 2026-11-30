from pathlib import Path
import csv
import cv2

ROOT = Path(__file__).resolve().parent

SOURCE_DIR = (
    ROOT
    / "outputs"
    / "combined_identity_test"
    / "whole_body"
    / "manual_verified"
    / "SHEEP001"
    / "manual_crop_20261104_203547"
    / "crops"
)

OUTPUT_DIR = (
    ROOT
    / "outputs"
    / "combined_identity_test"
    / "face_muzzle"
    / "manual_verified"
    / "SHEEP001"
    / "crops"
)
PREVIEW_DIR = OUTPUT_DIR.parent / "previews"
MANIFEST_PATH = OUTPUT_DIR.parent / "sheep_face_crop_manifest.csv"

if not SOURCE_DIR.exists():
    raise FileNotFoundError(
        f"Could not find the manually verified Sheep_1 whole-body crops:\n{SOURCE_DIR}"
    )

images = sorted(
    p for p in SOURCE_DIR.iterdir()
    if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
)

if not images:
    raise FileNotFoundError(f"No source images found in: {SOURCE_DIR}")

# Never overwrite any previous experimental crops or manifests.
if OUTPUT_DIR.exists() and any(OUTPUT_DIR.iterdir()):
    raise FileExistsError(
        f"Output folder already contains files: {OUTPUT_DIR}\n"
        "Inspect the existing files first. Do not delete or overwrite them."
    )
if MANIFEST_PATH.exists():
    raise FileExistsError(
        f"Manifest already exists: {MANIFEST_PATH}\n"
        "Inspect it before running again."
    )

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

rows = []

for index, source_path in enumerate(images, start=1):
    image = cv2.imread(str(source_path))
    if image is None:
        print(f"Skipping unreadable image: {source_path.name}")
        continue

    print(f"\nSelect ONLY the green-marked target sheep's head in {source_path.name}")
    print("Include forehead, eyes, nose/muzzle and visible ears.")
    print("Avoid the other sheep and excessive background.")
    print("Press ENTER/SPACE to save, or C to cancel this image.")

    roi = cv2.selectROI(
        f"Sheep_1 face selection - {source_path.name}",
        image,
        showCrosshair=True,
        fromCenter=False
    )
    cv2.destroyAllWindows()

    x, y, w, h = map(int, roi)
    if w <= 0 or h <= 0:
        print(f"Cancelled: {source_path.name}")
        continue

    crop = image[y:y+h, x:x+w]
    if crop.size == 0:
        print(f"Empty crop; skipped: {source_path.name}")
        continue

    output_name = f"{source_path.stem}_Sheep1_face.jpg"
    output_path = OUTPUT_DIR / output_name
    preview_path = PREVIEW_DIR / f"{source_path.stem}_preview.jpg"

    if output_path.exists() or preview_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite an existing output for {source_path.name}"
        )

    cv2.imwrite(str(output_path), crop)

    preview = image.copy()
    cv2.rectangle(preview, (x, y), (x+w, y+h), (0, 255, 0), 3)
    cv2.imwrite(str(preview_path), preview)

    rows.append({
        "animal_id": "SHEEP001",
        "animal_name": "Sheep_1",
        "source_image": source_path.name,
        "face_crop": output_name,
        "x": x,
        "y": y,
        "width": w,
        "height": h,
        "manual_label": "Sheep",
    })
    print(f"Saved: {output_path}")

with MANIFEST_PATH.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=[
        "animal_id", "animal_name", "source_image", "face_crop",
        "x", "y", "width", "height", "manual_label"
    ])
    writer.writeheader()
    writer.writerows(rows)

print(f"\nCompleted. Sheep_1 face crops saved: {len(rows)}")
print(f"Crops: {OUTPUT_DIR}")
print(f"Previews: {PREVIEW_DIR}")
print(f"Manifest: {MANIFEST_PATH}")
print("\nOnly experimental output files were created. Original registrations and embeddings were not changed.")
