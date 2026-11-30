
from pathlib import Path
import csv
import shutil

ROOT = Path(__file__).resolve().parent

BASE = ROOT / "outputs" / "combined_identity_test"
SOURCE_DIR = BASE / "whole_body" / "detected_crops"
CLEAN_DIR = BASE / "whole_body" / "clean_reference_crops"
REPORT_DIR = BASE / "reports"

REPORT = REPORT_DIR / "whole_body_detection_report.csv"
CLEAN_REPORT = REPORT_DIR / "clean_whole_body_manifest.csv"
EXCLUDED_REPORT = REPORT_DIR / "excluded_whole_body_crops.csv"

# Never overwrite an earlier experiment.
if CLEAN_DIR.exists() or CLEAN_REPORT.exists() or EXCLUDED_REPORT.exists():
    raise SystemExit(
        "Previous cleaning output exists. Rename the old output files "
        "before running again."
    )

with REPORT.open("r", newline="", encoding="utf-8-sig") as f:
    detections = list(csv.DictReader(f))

clean_rows = []
excluded_rows = []

for row in detections:
    animal_id = row["animal_id_folder"]
    source_image = row["source_image"]
    detection_number = int(row["detection_number"])
    predicted_class = row["detected_class"]
    confidence = float(row["confidence"])

    source_stem = Path(source_image).stem
    crop_folder = SOURCE_DIR / animal_id

    # Match the source image and detection number.
    prefix = f"{source_stem}_{detection_number:02d}_"

    candidates = [
        p for p in crop_folder.glob("*.jpg")
        if p.name.startswith(prefix)
    ]

    if len(candidates) != 1:
        excluded_rows.append({
            "animal_id": animal_id,
            "source_image": source_image,
            "reason": f"Expected one matching crop; found {len(candidates)}"
        })
        continue

    crop_path = candidates[0]
    keep = False
    final_species = predicted_class
    reason = ""

    if animal_id == "COW002":
        keep = predicted_class == "Cow"
        final_species = "Cow"
        reason = "Valid Cow detection" if keep else "Incorrect class"

    elif animal_id == "COW369":
        keep = (
            predicted_class == "Cow"
            and detection_number == 1
        )
        final_species = "Cow"
        reason = (
            "Primary full-body Cow detection"
            if keep else "Secondary or incorrect detection"
        )

    elif animal_id == "SHEEP001":
        keep = predicted_class in ("Sheep", "Goat")
        final_species = "Sheep"
        reason = (
            "Provisional manual Sheep label; visual review required"
            if keep else "Not a Sheep/Goat candidate"
        )

    else:
        reason = "Unknown animal ID"

    if keep:
        destination_folder = CLEAN_DIR / animal_id
        destination_folder.mkdir(parents=True, exist_ok=True)

        destination = destination_folder / crop_path.name
        shutil.copy2(crop_path, destination)

        clean_rows.append({
            "animal_id": animal_id,
            "source_image": source_image,
            "crop_filename": crop_path.name,
            "original_predicted_class": predicted_class,
            "corrected_experimental_species": final_species,
            "confidence": confidence,
            "decision": reason,
            "crop_path": str(destination.relative_to(ROOT))
        })
    else:
        excluded_rows.append({
            "animal_id": animal_id,
            "source_image": source_image,
            "crop_filename": crop_path.name,
            "reason": reason
        })


def save_csv(path, rows):
    if not rows:
        print(f"No rows to write: {path.name}")
        return

    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


REPORT_DIR.mkdir(parents=True, exist_ok=True)
CLEAN_DIR.mkdir(parents=True, exist_ok=True)

save_csv(CLEAN_REPORT, clean_rows)
save_csv(EXCLUDED_REPORT, excluded_rows)

print("\nCLEANING RESULTS")
print("================")
print("Clean crops:", len(clean_rows))
print("Excluded detections:", len(excluded_rows))

for animal_id in ("COW002", "COW369", "SHEEP001"):
    count = sum(r["animal_id"] == animal_id for r in clean_rows)
    print(f"{animal_id}: {count}")

print("\nClean dataset:", CLEAN_DIR)
print("Clean manifest:", CLEAN_REPORT)
print("Excluded report:", EXCLUDED_REPORT)
print("\nOriginal crops and registration data were not modified.")
