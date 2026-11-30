
from pathlib import Path
import cv2
import math

ROOT = Path(__file__).resolve().parents[1]

SOURCE_FOLDERS = [
    ROOT / "data" / "registered",
    ROOT / "data" / "registration_photos",
    ROOT / "outputs" / "identity_audit",
]

OUTPUT = ROOT / "outputs" / "identity_audit"
OUTPUT.mkdir(parents=True, exist_ok=True)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

THUMB_W = 240
THUMB_H = 190
LABEL_H = 35
COLS = 3


def create_contact_sheet(folder):
    images = sorted(
        p for p in folder.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )

    if not images:
        print(f"No images: {folder}")
        return

    rows = math.ceil(len(images) / COLS)

    sheet = 255 * (
        __import__("numpy").ones(
            (rows * (THUMB_H + LABEL_H),
             COLS * THUMB_W, 3),
            dtype="uint8"
        )
    )

    import numpy as np
    sheet = sheet.astype(np.uint8)

    for index, image_path in enumerate(images):
        image = cv2.imread(str(image_path))

        if image is None:
            print(f"Could not read: {image_path}")
            continue

        h, w = image.shape[:2]
        scale = min(THUMB_W / w, THUMB_H / h)

        new_w = max(1, int(w * scale))
        new_h = max(1, int(h * scale))

        resized = cv2.resize(image, (new_w, new_h))

        row = index // COLS
        col = index % COLS

        x = col * THUMB_W + (THUMB_W - new_w) // 2
        y = row * (THUMB_H + LABEL_H) + (THUMB_H - new_h) // 2

        sheet[y:y + new_h, x:x + new_w] = resized

        label = image_path.name[:32]
        label_y = row * (THUMB_H + LABEL_H) + THUMB_H + 23

        cv2.putText(
            sheet,
            label,
            (col * THUMB_W + 5, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (0, 0, 0),
            1,
            cv2.LINE_AA
        )

    output_file = OUTPUT / f"{folder.parent.name}_{folder.name}.jpg"
    cv2.imwrite(str(output_file), sheet)

    print(f"Created: {output_file}")
    print(f"Images: {len(images)}")


for source in SOURCE_FOLDERS:
    if not source.exists():
        continue

    for folder in sorted(source.iterdir()):
        if folder.is_dir():
            create_contact_sheet(folder)

print("\nContact sheet generation complete.")
print(f"Output directory: {OUTPUT}")
