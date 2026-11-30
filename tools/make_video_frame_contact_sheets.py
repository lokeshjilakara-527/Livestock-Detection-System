
from pathlib import Path
import cv2
import math

ROOT = Path(__file__).resolve().parent.parent

INPUT_ROOT = ROOT / "data" / "identity_v2" / "extracted_videos"
OUTPUT_ROOT = ROOT / "outputs" / "identity_audit"

COLUMNS = 3
THUMB_WIDTH = 400
THUMB_HEIGHT = 250
LABEL_HEIGHT = 45
PADDING = 12


def make_contact_sheet(animal_id):

    animal_folder = INPUT_ROOT / animal_id

    if not animal_folder.exists():
        print(f"Missing folder: {animal_folder}")
        return

    image_files = sorted(animal_folder.glob("*/*.jpg"))

    if not image_files:
        print(f"No extracted images found for {animal_id}")
        return

    print(f"\nProcessing {animal_id}: {len(image_files)} images")

    rows = math.ceil(len(image_files) / COLUMNS)

    cell_width = THUMB_WIDTH + 2 * PADDING
    cell_height = THUMB_HEIGHT + LABEL_HEIGHT + 2 * PADDING

    sheet = 255 * (
        __import__("numpy").ones(
            (rows * cell_height, COLUMNS * cell_width, 3),
            dtype="uint8"
        )
    )

    for index, image_path in enumerate(image_files):

        image = cv2.imread(str(image_path))

        if image is None:
            print(f"Could not read: {image_path.name}")
            continue

        height, width = image.shape[:2]

        scale = min(
            THUMB_WIDTH / width,
            THUMB_HEIGHT / height
        )

        new_width = int(width * scale)
        new_height = int(height * scale)

        resized = cv2.resize(
            image,
            (new_width, new_height),
            interpolation=cv2.INTER_AREA
        )

        x = (index % COLUMNS) * cell_width
        y = (index // COLUMNS) * cell_height

        image_x = x + PADDING + (THUMB_WIDTH - new_width) // 2
        image_y = y + PADDING + (THUMB_HEIGHT - new_height) // 2

        sheet[
            image_y:image_y + new_height,
            image_x:image_x + new_width
        ] = resized

        label = image_path.name

        cv2.putText(
            sheet,
            label,
            (x + PADDING, y + PADDING + THUMB_HEIGHT + 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (0, 0, 0),
            1,
            cv2.LINE_AA
        )

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    output_path = OUTPUT_ROOT / f"video_frames_{animal_id}.jpg"

    cv2.imwrite(
        str(output_path),
        sheet,
        [cv2.IMWRITE_JPEG_QUALITY, 95]
    )

    print(f"Created: {output_path}")


if __name__ == "__main__":

    make_contact_sheet("COW002")
    make_contact_sheet("COW369")

    print("\nContact sheet generation complete.")

