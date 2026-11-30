from pathlib import Path
import csv
import cv2

ROOT = Path(__file__).resolve().parent

SOURCE_DIR = (
    ROOT / "outputs" / "combined_identity_test" / "whole_body"
    / "manual_verified" / "SHEEP001"
    / "manual_crop_20261104_203547" / "crops"
)

OUTPUT_DIR = (
    ROOT / "outputs" / "combined_identity_test" / "face_muzzle"
    / "manual_verified" / "SHEEP001"
)

CROP_DIR = OUTPUT_DIR / "crops"
PREVIEW_DIR = OUTPUT_DIR / "previews"
MANIFEST = OUTPUT_DIR / "sheep_face_remaining_manifest.csv"

CROP_DIR.mkdir(parents=True, exist_ok=True)
PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

sources = sorted(SOURCE_DIR.glob("ref_*_SHEEP001.jpg"))

if not sources:
    raise FileNotFoundError(f"No manually verified sheep crops found in:\n{SOURCE_DIR}")

print(f"Found {len(sources)} manually selected target-sheep body crops.")
print("Select the sheep's face/head area in each window.")
print("Press ENTER or SPACE to accept a rectangle; press C or ESC to skip an image.")
print("Existing face crops will be skipped, never overwritten.\n")

new_rows = []

for source in sources:
    ref_id = source.name.split("_")[1]
    output_crop = CROP_DIR / f"ref_{ref_id}_SHEEP001_face_v2.jpg"
    output_preview = PREVIEW_DIR / f"ref_{ref_id}_SHEEP001_face_v2_preview.jpg"

    if output_crop.exists():
        print(f"SKIPPING existing crop: {output_crop.name}")
        continue

    image = cv2.imread(str(source))
    if image is None:
        print(f"SKIPPING unreadable image: {source.name}")
        continue

    display = image.copy()
    cv2.putText(
        display,
        "Select face/head only - ENTER to accept, C to skip",
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )

    print(f"\nSource: {source.name}")
    roi = cv2.selectROI(
        "Select SHEEP001 face/head",
        display,
        showCrosshair=True,
        fromCenter=False,
    )
    cv2.destroyAllWindows()

    x, y, w, h = [int(v) for v in roi]
    if w <= 0 or h <= 0:
        print(f"Skipped: {source.name}")
        continue

    face_crop = image[y:y+h, x:x+w]
    if face_crop.size == 0:
        print(f"Skipped empty selection: {source.name}")
        continue

    preview = image.copy()
    cv2.rectangle(preview, (x, y), (x+w, y+h), (0, 255, 0), 3)
    cv2.putText(
        preview,
        "Selected SHEEP001 face/head",
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )

    # Guard against accidental overwrite immediately before saving.
    if output_crop.exists() or output_preview.exists():
        print(f"STOP: output appeared during selection; nothing overwritten for {source.name}")
        continue

    if not cv2.imwrite(str(output_crop), face_crop):
        print(f"ERROR saving crop for {source.name}")
        continue

    cv2.imwrite(str(output_preview), preview)

    new_rows.append({
        "source_image": source.name,
        "face_crop": output_crop.name,
        "x": x,
        "y": y,
        "width": w,
        "height": h,
        "selection": "manual",
        "animal_id": "SHEEP001",
        "animal_name": "Sheep_1",
    })
    print(f"Saved: {output_crop.name}")

if new_rows:
    write_header = not MANIFEST.exists()
    with MANIFEST.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(new_rows[0].keys()))
        if write_header:
            writer.writeheader()
        writer.writerows(new_rows)

print("\nFinished.")
print(f"New face crops created: {len(new_rows)}")
print(f"Crop folder: {CROP_DIR}")
print(f"Preview folder: {PREVIEW_DIR}")
print(f"Manifest: {MANIFEST}")
print("No original registrations, embeddings, database records, or model weights were changed.")
