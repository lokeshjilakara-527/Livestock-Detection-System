"""Build a one-class ("animal") YOLO dataset from the leakage-safe split lists.

Run:  python preprocessing/build_yolo_dataset.py cattle_image
Needs: data/raw/<name>/ and data/splits/<name>/{train,val,test}.txt
Output: data/processed/<name>_1class/  (images, labels, dataset.yaml)
"""
import argparse
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("train", "val", "test")


def convert_label(src: Path) -> list[str]:
    """Return YOLO lines with every class changed to 0 (box format only)."""
    out = []
    if not src.exists():
        return out
    for line in src.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        vals = [float(v) for v in parts[1:]]
        if len(vals) == 4:
            cx, cy, w, h = vals
        else:  # polygon -> bounding box
            xs, ys = vals[0::2], vals[1::2]
            cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
            w, h = max(xs) - min(xs), max(ys) - min(ys)
        out.append(f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("name", help="dataset folder name under data/raw, e.g. cattle_image")
    args = ap.parse_args()

    raw = PROJECT_ROOT / "data" / "raw" / args.name
    split_dir = PROJECT_ROOT / "data" / "splits" / args.name
    out_root = PROJECT_ROOT / "data" / "processed" / f"{args.name}_1class"
    if not raw.is_dir() or not split_dir.is_dir():
        print("Missing data/raw or data/splits folder for", args.name)
        return 1

    for split in SPLITS:
        list_file = split_dir / f"{split}.txt"
        if not list_file.exists():
            print("Missing", list_file)
            return 1
        img_out = out_root / split / "images"
        lab_out = out_root / split / "labels"
        for d in (img_out, lab_out):
            if d.exists():
                shutil.rmtree(d)  # rebuild cleanly
            d.mkdir(parents=True)

        n_img = n_box = n_empty = 0
        for line in list_file.read_text(encoding="utf-8").splitlines():
            img = Path(line.strip())
            if not img.is_file():
                print("Image missing:", img)
                return 1
            lines = convert_label(raw / "labels" / f"{img.stem}.txt")
            shutil.copy2(img, img_out / img.name)
            (lab_out / f"{img.stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""),
                                                       encoding="utf-8")
            n_img += 1
            n_box += len(lines)
            n_empty += 0 if lines else 1
        print(f"{split:<6} images={n_img:<5} boxes={n_box:<6} images without boxes={n_empty}")

    yaml_path = out_root / "dataset.yaml"
    yaml_path.write_text(
        f"path: {out_root.as_posix()}\n"
        "train: train/images\n"
        "val: val/images\n"
        "test: test/images\n"
        "names:\n"
        "  0: animal\n",
        encoding="utf-8",
    )
    print("\nDataset ready:", yaml_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())