
from pathlib import Path
from PIL import Image, ImageDraw
import math

PROJECT = Path(__file__).resolve().parent
OUTPUT = PROJECT / "outputs" / "diagnostics" / "reference_sheets"
OUTPUT.mkdir(parents=True, exist_ok=True)

ANIMALS = {
    "COW369_Laxman": PROJECT / "data" / "registered" / "COW369",
    "COW002_King": PROJECT / "data" / "registered" / "COW002",
}

THUMB_W = 220
THUMB_H = 190
LABEL_H = 30
COLUMNS = 4

for animal_name, folder in ANIMALS.items():
    photos = sorted(folder.glob("ref_*.jpg"))

    if not photos:
        print(f"No reference photos found for {animal_name}")
        continue

    rows = math.ceil(len(photos) / COLUMNS)

    sheet = Image.new(
        "RGB",
        (COLUMNS * THUMB_W, rows * (THUMB_H + LABEL_H)),
        "white"
    )

    draw = ImageDraw.Draw(sheet)

    for index, photo_path in enumerate(photos):
        try:
            image = Image.open(photo_path).convert("RGB")
            image.thumbnail((THUMB_W - 10, THUMB_H - 10))

            x = (index % COLUMNS) * THUMB_W
            y = (index // COLUMNS) * (THUMB_H + LABEL_H)

            image_x = x + (THUMB_W - image.width) // 2
            image_y = y + (THUMB_H - image.height) // 2

            sheet.paste(image, (image_x, image_y))
            draw.text(
                (x + 5, y + THUMB_H),
                photo_path.name,
                fill="black"
            )

        except Exception as error:
            print(f"Could not read {photo_path}: {error}")

    output_file = OUTPUT / f"{animal_name}.jpg"
    sheet.save(output_file, quality=95)

    print(f"Created: {output_file}")

print("\nReference photo sheets completed.")

