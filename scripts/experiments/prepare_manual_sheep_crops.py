"""Manually select the green-marked SHEEP001 from reference images.

Reads copied experimental reference images only. Writes new crops and a CSV
manifest to a new timestamped experiment folder. Does not modify registrations,
original images, database, embeddings, or model weights.
"""
from pathlib import Path
from datetime import datetime
import csv
import cv2

ROOT = Path(__file__).resolve().parent
SOURCE_DIR = ROOT / "outputs" / "combined_identity_test" / "whole_body" / "reference_images" / "SHEEP001"
OUT_BASE = ROOT / "outputs" / "combined_identity_test" / "whole_body" / "manual_verified" / "SHEEP001"

# ref_01 and ref_03 were black/empty in the contact sheet.
IMAGE_NAMES = [f"ref_{i:02d}.jpg" for i in [0, 2, 4, 5, 6, 7, 8, 9]]


def main():
    if not SOURCE_DIR.exists():
        raise SystemExit(f"Reference folder not found:\n{SOURCE_DIR}\nCheck that the experiment preparation step has been completed.")

    run_dir = OUT_BASE / datetime.now().strftime("manual_crop_%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=False)
    crop_dir = run_dir / "crops"
    preview_dir = run_dir / "previews"
    crop_dir.mkdir()
    preview_dir.mkdir()

    rows = []
    print("\nSHEEP001 manual crop selection")
    print("Target: sheep with GREEN forehead marking (not the blue/red collar sheep).")
    print("For each image: drag a box around the target sheep; include as much of its visible body as possible.")
    print("Press ENTER/SPACE to save the selection. Press C or ESC to skip that image.")
    print("If the green-marked sheep is not clearly visible, skip the image.\n")

    for name in IMAGE_NAMES:
        path = SOURCE_DIR / name
        if not path.exists():
            print(f"SKIP missing: {name}")
            rows.append([name, "missing", "", "", "", "", ""])
            continue

        image = cv2.imread(str(path))
        if image is None:
            print(f"SKIP unreadable: {name}")
            rows.append([name, "unreadable", "", "", "", "", ""])
            continue

        # Resize only for on-screen selection; map selected coordinates back to original pixels.
        h, w = image.shape[:2]
        max_w, max_h = 1400, 900
        scale = min(max_w / w, max_h / h, 1.0)
        display = cv2.resize(image, (int(w * scale), int(h * scale))) if scale < 1 else image.copy()
        cv2.putText(display, f"{name} - select GREEN-MARKED SHEEP; C/ESC = skip",
                    (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
        print(f"Selecting: {name}")
        x, y, rw, rh = cv2.selectROI("SHEEP001 - manual selection", display,
                                    showCrosshair=True, fromCenter=False)
        if rw <= 0 or rh <= 0:
            print(f"  Skipped: {name}")
            rows.append([name, "skipped", "", "", "", "", ""])
            continue

        # Convert display coordinates back to original image coordinates.
        x1 = max(0, int(round(x / scale)))
        y1 = max(0, int(round(y / scale)))
        x2 = min(w, int(round((x + rw) / scale)))
        y2 = min(h, int(round((y + rh) / scale)))
        crop = image[y1:y2, x1:x2]
        if crop.size == 0:
            print(f"  Empty crop; skipped: {name}")
            rows.append([name, "empty_crop", "", "", "", "", ""])
            continue

        crop_path = crop_dir / f"{Path(name).stem}_SHEEP001.jpg"
        preview_path = preview_dir / f"{Path(name).stem}_selection.jpg"
        cv2.imwrite(str(crop_path), crop)
        annotated = image.copy()
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 4)
        cv2.putText(annotated, "MANUAL SHEEP001", (x1, max(35, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 3, cv2.LINE_AA)
        cv2.imwrite(str(preview_path), annotated)
        rows.append([name, "selected", x1, y1, x2, y2, str(crop_path.relative_to(run_dir))])
        print(f"  Saved crop: {crop_path.name}")

    cv2.destroyAllWindows()
    report = run_dir / "manual_crop_manifest.csv"
    with report.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["source_image", "status", "x1", "y1", "x2", "y2", "crop_file"])
        writer.writerows(rows)

    selected = sum(1 for row in rows if row[1] == "selected")
    print("\nCompleted.")
    print(f"Selected crops: {selected}")
    print(f"Crops folder:   {crop_dir}")
    print(f"Preview folder: {preview_dir}")
    print(f"Manifest:       {report}")
    print("No original registration data or embeddings were changed.")


if __name__ == "__main__":
    main()
