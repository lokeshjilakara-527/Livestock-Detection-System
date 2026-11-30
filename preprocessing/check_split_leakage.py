"""Count test images that have a near-duplicate in the train split.

Run:  python preprocessing/check_split_leakage.py "data/raw/Animal Detection.v1i.yolov8"
"""
import argparse
import sys
from pathlib import Path

from PIL import Image

EXT = {".jpg", ".jpeg", ".png"}


def dhash(path: Path, size: int = 8) -> int:
    with Image.open(path) as im:
        im = im.convert("L").resize((size + 1, size), Image.LANCZOS)
    d = im.tobytes()
    bits = 0
    for r in range(size):
        for c in range(size):
            bits = (bits << 1) | int(d[r * (size + 1) + c] > d[r * (size + 1) + c + 1])
    return bits


def hashes(folder: Path) -> dict[Path, int]:
    return {p: dhash(p) for p in sorted(folder.iterdir()) if p.suffix.lower() in EXT}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--hamming", type=int, default=4)
    args = ap.parse_args()
    root = Path(args.root)
    train_dir, test_dir = root / "train" / "images", root / "test" / "images"
    if not train_dir.is_dir() or not test_dir.is_dir():
        print("Expected train/images and test/images inside", root)
        return 1

    train, test = hashes(train_dir), hashes(test_dir)
    leaked = []
    for tp, th in test.items():
        for rp, rh in train.items():
            if (th ^ rh).bit_count() <= args.hamming:
                leaked.append((tp.name, rp.name))
                break
    print(f"Train images: {len(train)}  Test images: {len(test)}")
    print(f"Test images with a near-duplicate in train: {len(leaked)} "
          f"({100 * len(leaked) / max(len(test), 1):.1f}%)")
    for a, b in leaked[:10]:
        print(f"  test {a}  ~  train {b}")
    return 0


if __name__ == "__main__":
    sys.exit(main())