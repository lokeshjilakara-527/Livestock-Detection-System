import argparse
import sys
from collections import Counter
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
IGNORE_TXT = {"classes.txt", "readme.txt", "labels.txt", "license.txt"}


def check_image(path: Path):
    """Return ((width, height), None) if the image opens, else (None, error)."""
    try:
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            return im.size, None
    except Exception as exc:  # corrupted or unsupported file
        return None, str(exc)


def check_yolo_label(path: Path):
    """Return (class_ids, problems) for one YOLO label file."""
    class_ids, problems = [], []
    text = path.read_text(encoding="utf-8", errors="ignore")
    for n, line in enumerate(text.splitlines(), start=1):
        parts = line.split()
        if not parts:
            continue
        if not (len(parts) == 5 or (len(parts) > 5 and len(parts) % 2 == 1)):
            problems.append(f"{path.name}:{n} unexpected field count {len(parts)}")
            continue
        try:
            cls = int(float(parts[0]))
            coords = [float(v) for v in parts[1:]]
        except ValueError:
            problems.append(f"{path.name}:{n} non-numeric value")
            continue
        if any(v < 0.0 or v > 1.0 for v in coords):
            problems.append(f"{path.name}:{n} coordinate outside 0-1")
        class_ids.append(cls)
    return class_ids, problems


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect a dataset folder")
    parser.add_argument("folder", help="Path to the dataset folder")
    args = parser.parse_args()

    root = Path(args.folder)
    if not root.is_dir():
        print(f"Folder not found: {root}")
        return 1

    lines: list[str] = []

    def out(msg: str = "") -> None:
        print(msg)
        lines.append(msg)

    files = [p for p in root.rglob("*") if p.is_file()]
    out(f"Dataset folder : {root.resolve()}")
    out(f"Total files    : {len(files)}")
    total_mb = sum(p.stat().st_size for p in files) / 1_000_000
    out(f"Total size     : {total_mb:.1f} MB")

    out("\n--- File types ---")
    ext_counts = Counter(p.suffix.lower() or "(none)" for p in files)
    for ext, count in ext_counts.most_common():
        out(f"{ext:<10} {count}")

    out("\n--- Top-level contents ---")
    for child in sorted(root.iterdir()):
        if child.is_dir():
            n = sum(1 for p in child.rglob("*") if p.is_file())
            out(f"[folder] {child.name:<30} {n} files")
        else:
            out(f"[file]   {child.name}")

    images = [p for p in files if p.suffix.lower() in IMAGE_EXT]
    out(f"\n--- Images ({len(images)}) ---")
    corrupted, sizes = [], Counter()
    for img in images:
        size, err = check_image(img)
        if err:
            corrupted.append((img, err))
        else:
            sizes[size] += 1
    out(f"Corrupted images : {len(corrupted)}")
    for img, err in corrupted[:10]:
        out(f"  {img.relative_to(root)} -> {err}")
    if sizes:
        widths = [s[0] for s in sizes.elements()]
        heights = [s[1] for s in sizes.elements()]
        out(f"Width range      : {min(widths)} - {max(widths)}")
        out(f"Height range     : {min(heights)} - {max(heights)}")
        out(f"Most common size : {sizes.most_common(1)[0]}")

    image_stems = {p.stem for p in images}
    txt_files = [p for p in files
                 if p.suffix.lower() == ".txt" and p.name.lower() not in IGNORE_TXT]
    label_files = [p for p in txt_files if p.stem in image_stems]
    out(f"\n--- YOLO-style labels ---")
    out(f".txt files matching an image name : {len(label_files)}")
    if label_files:
        class_counter, all_problems = Counter(), []
        for lab in label_files:
            ids, problems = check_yolo_label(lab)
            class_counter.update(ids)
            all_problems.extend(problems)
        out(f"Class IDs found (id: boxes)       : {dict(sorted(class_counter.items()))}")
        out(f"Label problems                    : {len(all_problems)}")
        for p in all_problems[:10]:
            out(f"  {p}")
        label_stems = {p.stem for p in label_files}
        out(f"Images without a label file       : {len(image_stems - label_stems)}")

    other = {".xml": "Pascal VOC", ".json": "JSON/COCO", ".csv": "CSV"}
    for ext, name in other.items():
        n = ext_counts.get(ext, 0)
        if n:
            out(f"\nFound {n} {ext} file(s): possibly {name} annotations")

    report_dir = PROJECT_ROOT / "outputs" / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    report = report_dir / f"inspect_{root.name}.txt"
    report.write_text("\n".join(lines), encoding="utf-8")
    out(f"\nReport saved to {report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())