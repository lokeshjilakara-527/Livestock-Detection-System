from pathlib import Path
import cv2
import csv

ROOT = Path(__file__).resolve().parent

SOURCE = (
    ROOT / "outputs" / "combined_identity_test" / "whole_body"
    / "manual_verified" / "SHEEP001"
    / "manual_crop_20261104_203547" / "crops"
    / "ref_00_SHEEP001.jpg"
)

OUT_DIR = (
    ROOT / "outputs" / "combined_identity_test" / "face_muzzle"
    / "manual_verified" / "SHEEP001" / "crops"
)
PREVIEW_DIR = OUT_DIR.parent / "previews"

OUT_FILE = OUT_DIR / "ref_00_SHEEP001_face_v2.jpg"
PREVIEW_FILE = PREVIEW_DIR / "ref_00_SHEEP001_face_v2_preview.jpg"
MANIFEST = OUT_DIR.parent / "ref_00_face_v2_manifest.csv"

if not SOURCE.exists():
    raise FileNotFoundError(f"Original manually verified source image not found:\n{SOURCE}")

for path in (OUT_FILE, PREVIEW_FILE, MANIFEST):
    if path.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing file:\n{path}\n"
            "Inspect it first or choose a new output filename."
        )

image = cv2.imread(str(SOURCE))
if image is None:
    raise RuntimeError(f"Could not read image: {SOURCE}")

print("Select ONLY Sheep_1's head/face.")
print("Include the green forehead marking, visible eye, nose/muzzle and visible ear.")
print("Do NOT select the whole body or the neighbouring sheep.")
print("This is a side view, so one visible eye is acceptable.")
print("Press ENTER/SPACE to save; press C to cancel.")

roi = cv2.selectROI(
    "SHEEP001 - tight face crop v2",
    image,
    showCrosshair=True,
    fromCenter=False
)
cv2.destroyAllWindows()

x, y, w, h = map(int, roi)
if w <= 0 or h <= 0:
    raise SystemExit("Selection cancelled. No output was created.")

crop = image[y:y+h, x:x+w]
if crop.size == 0:
    raise RuntimeError("Selected crop is empty.")

OUT_DIR.mkdir(parents=True, exist_ok=True)
PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

preview = image.copy()
cv2.rectangle(preview, (x, y), (x+w, y+h), (0, 255, 0), 3)

if not cv2.imwrite(str(OUT_FILE), crop):
    raise RuntimeError(f"Failed to save crop: {OUT_FILE}")
if not cv2.imwrite(str(PREVIEW_FILE), preview):
    raise RuntimeError(f"Failed to save preview: {PREVIEW_FILE}")

with MANIFEST.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=["animal_id", "animal_name", "source_image",
                    "face_crop", "x", "y", "width", "height", "manual_label"]
    )
    writer.writeheader()
    writer.writerow({
        "animal_id": "SHEEP001",
        "animal_name": "Sheep_1",
        "source_image": SOURCE.name,
        "face_crop": OUT_FILE.name,
        "x": x, "y": y, "width": w, "height": h,
        "manual_label": "Sheep"
    })

print(f"\nSaved face crop: {OUT_FILE}")
print(f"Saved selection preview: {PREVIEW_FILE}")
print(f"Saved manifest: {MANIFEST}")
print("Existing crops and all original registrations/embeddings were left untouched.")
