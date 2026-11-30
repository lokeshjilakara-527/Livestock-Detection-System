import sys
from pathlib import Path

from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PREVIEW = PROJECT_ROOT / "outputs" / "reports" / "class_preview"
W, H = 640, 320


def build(class_ids, name):
    sheet = Image.new("RGB", (W * 2, H * 3), "black")
    for i, cls in enumerate(class_ids):
        path = PREVIEW / f"class_{cls:02d}.jpg"
        if not path.exists():
            continue
        tile = Image.open(path).resize((W, H))
        ImageDraw.Draw(tile).text((8, H - 20), f"CLASS {cls}", fill="yellow")
        sheet.paste(tile, ((i % 2) * W, (i // 2) * H))
    sheet.save(PREVIEW / name)
    print("saved", PREVIEW / name)


def main() -> int:
    if not PREVIEW.is_dir():
        print("Run class_preview.py first")
        return 1
    build([0, 1, 2, 3, 4, 5], "montage_A.jpg")
    build([6, 7, 8, 9, 10, 11], "montage_B.jpg")
    return 0


if __name__ == "__main__":
    sys.exit(main())