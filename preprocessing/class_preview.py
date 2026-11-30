import argparse
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TILE = 320
COLS, ROWS = 4, 2
random.seed(42)


def read_boxes(label_path: Path):
    """Return list of (class_id, cx, cy, w, h) from a YOLO label file."""
    boxes = []
    for line in label_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        cls = int(float(parts[0]))
        vals = [float(v) for v in parts[1:]]
        if len(vals) == 4:
            cx, cy, w, h = vals
        else:  # polygon: convert to a bounding box
            xs, ys = vals[0::2], vals[1::2]
            cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
            w, h = max(xs) - min(xs), max(ys) - min(ys)
        boxes.append((cls, cx, cy, w, h))
    return boxes


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("folder")
    args = parser.parse_args()

    root = Path(args.folder)
    img_dir, lab_dir = root / "images", root / "labels"
    if not img_dir.is_dir() or not lab_dir.is_dir():
        print("Expected images/ and labels/ folders inside", root)
        return 1

    images = sorted(img_dir.glob("*.jpg"))
    by_class = defaultdict(list)
    boxes_cache = {}
    for img in images:
        lab = lab_dir / f"{img.stem}.txt"
        if not lab.exists():
            continue
        boxes = read_boxes(lab)
        boxes_cache[img] = boxes
        for cls in {b[0] for b in boxes}:
            by_class[cls].append(img)

    # Source-group analysis (Roboflow adds ".rf.<hash>" to augmented copies)
    groups = Counter(re.split(r"\.rf\.", img.name)[0] for img in images)
    sizes = Counter(groups.values())
    print(f"Images                    : {len(images)}")
    print(f"Unique source groups      : {len(groups)}")
    print(f"Copies per source (n:cnt) : {dict(sorted(sizes.items()))}")
    video_like = sum(1 for g in groups if "mp4" in g.lower())
    print(f"Source groups from videos : {video_like} (names containing 'mp4')")

    out_dir = PROJECT_ROOT / "outputs" / "reports" / "class_preview"
    out_dir.mkdir(parents=True, exist_ok=True)
    colors = ["red", "lime", "cyan", "yellow", "magenta", "orange"]

    for cls in sorted(by_class):
        picks = random.sample(by_class[cls], min(COLS * ROWS, len(by_class[cls])))
        sheet = Image.new("RGB", (TILE * COLS, TILE * ROWS), "black")
        for i, img_path in enumerate(picks):
            im = Image.open(img_path).convert("RGB").resize((TILE, TILE))
            draw = ImageDraw.Draw(im)
            for c, cx, cy, w, h in boxes_cache[img_path]:
                x1, y1 = (cx - w / 2) * TILE, (cy - h / 2) * TILE
                x2, y2 = (cx + w / 2) * TILE, (cy + h / 2) * TILE
                width = 4 if c == cls else 1
                draw.rectangle([x1, y1, x2, y2],
                               outline=colors[c % len(colors)] if c == cls else "white",
                               width=width)
                if c == cls:
                    draw.text((x1 + 3, y1 + 3), f"class {c}", fill="yellow")
            sheet.paste(im, ((i % COLS) * TILE, (i // COLS) * TILE))
        sheet.save(out_dir / f"class_{cls:02d}.jpg")
        print(f"class {cls:>2}: {len(by_class[cls])} images -> class_{cls:02d}.jpg")

    print(f"\nOpen the pictures in: {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())