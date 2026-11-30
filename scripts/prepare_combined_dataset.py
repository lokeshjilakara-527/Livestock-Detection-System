
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]

DOMESTIC_ROOT = Path(
    r"C:\Users\lokes\Downloads\Data\Animal Detection.v1i.yolov8"
)
WILDLIFE_ROOT = Path(
    r"C:\Users\lokes\Downloads\WildlifeDetection"
)
OUTPUT_ROOT = ROOT / "data" / "combined_wildlife_v2"
SPLITS = {
    "train": ("train", "train"),
    "val": ("valid", "valid"),
    "test": ("test", "test"),
}

# Unified class IDs: 0-4 are the domestic classes.
CLASS_NAMES = [
    "Buffalo", "Camel", "Cow", "Goat", "Sheep",
    "Elephant", "Flamingo", "Giraffe", "Bear", "Cheetah",
    "Deer", "Fox", "Human", "Hyena", "Lion", "Spider",
    "Tiger", "Wild_Boar", "Wolf", "Zebra",
]

# Wildlife dataset class ID -> unified class ID.
WILDLIFE_MAP = {
    0: 5,   # Elephant
    1: 6,   # Flamingo
    2: 7,   # Giraffe
    3: 8,   # bear
    4: 9,   # cheetha -> Cheetah
    5: 10,  # deer
    6: 11,  # fox
    7: 3,   # goat -> existing domestic Goat
    8: 12,  # human
    9: 13,  # hyne -> Hyena
    10: 14, # lion
    11: 15, # spider
    12: 16, # tiger
    13: 17, # wild Boar
    14: 18, # wolf
    15: 19, # zebra
}

DOMESTIC_MAP = {i: i for i in range(5)}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def image_files(folder):
    return sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def convert_label_line(line, class_map, source, label_path, line_no):
    """Convert a YOLO box or polygon annotation into a YOLO box."""
    parts = line.split()
    if not parts:
        return None

    try:
        old_id_float = float(parts[0])
        old_id = int(old_id_float)
        values = [float(v) for v in parts[1:]]
    except ValueError as exc:
        raise ValueError(
            f"Invalid number in {label_path}, line {line_no}"
        ) from exc 

    if old_id_float != old_id or old_id not in class_map:
        raise ValueError(
            f"Unknown class ID {parts[0]} in {label_path}, "
            f"line {line_no}"
        )

    # Standard YOLO bounding box: class, x_center, y_center, width, height.
    if len(values) == 4:
        x, y, w, h = values
        if w <= 0 or h <= 0:
            raise ValueError(f"Invalid box in {label_path}, line {line_no}")

    # YOLO segmentation polygon: class, x1, y1, x2, y2, ...
    elif len(values) >= 6 and len(values) % 2 == 0:
        xs = values[0::2]
        ys = values[1::2]

        if any(v < 0 or v > 1 for v in values):
            raise ValueError(
                f"Polygon coordinates outside [0,1] in {label_path}, "
                f"line {line_no}"
            )

        xmin, xmax = min(xs), max(xs)
        ymin, ymax = min(ys), max(ys)
        x = (xmin + xmax) / 2
        y = (ymin + ymax) / 2
        w = xmax - xmin
        h = ymax - ymin

        if w <= 0 or h <= 0:
            raise ValueError(f"Degenerate polygon in {label_path}, line {line_no}")

    else:
        raise ValueError(
            f"Unexpected annotation with {len(values)} coordinates in "
            f"{label_path}, line {line_no}. Expected 4 box values or "
            "at least 6 polygon values in coordinate pairs."
        )

    if any(v < 0 or v > 1 for v in (x, y, w, h)):
        raise ValueError(
            f"Invalid normalized box in {label_path}, line {line_no}"
        )

    return (
        f"{class_map[old_id]} "
        f"{x:.8f} {y:.8f} {w:.8f} {h:.8f}"
    )


def read_converted_label(label_path, class_map, source):
    if not label_path.exists():
        raise FileNotFoundError(f"Missing label: {label_path}")

    output_lines = []
    for line_no, line in enumerate(
        label_path.read_text(encoding="utf-8-sig").splitlines(), start=1
    ):
        if not line.strip():
            continue

        converted = convert_label_line(
            line, class_map, source, label_path, line_no
        )
        if converted:
            output_lines.append(converted)

    return output_lines


def inspect_source(root, split, class_map, source):
    image_dir = root / split / "images"
    label_dir = root / split / "labels"

    if not image_dir.is_dir() or not label_dir.is_dir():
        raise FileNotFoundError(
            f"Expected images and labels folders under {root / split}"
        )

    images = image_files(image_dir)
    if not images:
        raise RuntimeError(f"No images found in {image_dir}")

    checked = []
    for image_path in images:
        label_path = label_dir / f"{image_path.stem}.txt"
        converted = read_converted_label(
            label_path, class_map, source
        )
        checked.append((image_path, converted))

    return checked


def main():
    if not DOMESTIC_ROOT.is_dir():
        sys.exit(f"Domestic dataset not found: {DOMESTIC_ROOT}")
    if not WILDLIFE_ROOT.is_dir():
        sys.exit(f"Wildlife dataset not found: {WILDLIFE_ROOT}")

    # Avoid overwriting previous output.
    if OUTPUT_ROOT.exists() and any(OUTPUT_ROOT.rglob("*")):
        sys.exit(
            f"Output folder is not empty: {OUTPUT_ROOT}\n"
            "Move or rename it before running this script again."
        )

    print("Validating every source label before copying...")
    validated = {}

    try:
        for output_split, (domestic_split, wildlife_split) in SPLITS.items():
            validated[output_split] = {
                "domestic": inspect_source(
                    DOMESTIC_ROOT, domestic_split,
                    DOMESTIC_MAP, "domestic"
                ),
                "wildlife": inspect_source(
                    WILDLIFE_ROOT, wildlife_split,
                    WILDLIFE_MAP, "wildlife"
                ),
            }
            print(
                f"{output_split}: "
                f"{len(validated[output_split]['domestic'])} domestic, "
                f"{len(validated[output_split]['wildlife'])} wildlife images"
            )
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        sys.exit(
            "\nValidation failed. No dataset files were copied.\n"
            f"{exc}"
        )

    print("\nValidation passed. Creating the combined dataset...")

    for split, sources in validated.items():
        out_images = OUTPUT_ROOT / "images" / split
        out_labels = OUTPUT_ROOT / "labels" / split
        out_images.mkdir(parents=True, exist_ok=True)
        out_labels.mkdir(parents=True, exist_ok=True)

        for source_name in ("domestic", "wildlife"):
            for image_path, label_lines in sources[source_name]:
                # Prefix filenames to prevent collisions between datasets.
                new_stem = f"{source_name}_{image_path.stem}"
                destination_image = out_images / (
                    new_stem + image_path.suffix.lower()
                )
                destination_label = out_labels / (new_stem + ".txt")

                shutil.copy2(image_path, destination_image)
                destination_label.write_text(
                    "\n".join(label_lines) + ("\n" if label_lines else ""),
                    encoding="utf-8"
                )

    yaml_lines = [
        f"path: {OUTPUT_ROOT.as_posix()}",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        "",
        f"nc: {len(CLASS_NAMES)}",
        "names:",
    ]
    yaml_lines.extend(
        f"  {i}: {name}" for i, name in enumerate(CLASS_NAMES)
    )

    yaml_path = OUTPUT_ROOT / "data.yaml"
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    yaml_path.write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")

    print("\nCombined dataset created successfully.")
    print("Dataset YAML:", yaml_path)
    print("Classes:", len(CLASS_NAMES))
    print("Original datasets were not modified.")


if __name__ == "__main__":
    main()
