import argparse
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def source_key(stem: str) -> str:
    """'-OWS_mp4-105_jpg.rf.abc' -> '-OWS_mp4'; 'img00098-2_jpg.rf.x' -> 'img00098'."""
    stem = re.split(r"_jpg\.rf\.", stem)[0]
    return re.sub(r"-\d+$", "", stem)


def dhash(path: Path, size: int = 8) -> int:
    """64-bit difference hash: similar pictures give similar bit patterns."""
    with Image.open(path) as im:
        im = im.convert("L").resize((size + 1, size), Image.LANCZOS)
    data = im.tobytes()
    bits = 0
    for row in range(size):
        for col in range(size):
            left = data[row * (size + 1) + col]
            right = data[row * (size + 1) + col + 1]
            bits = (bits << 1) | int(left > right)
    return bits


class UnionFind:
    def __init__(self, items):
        self.parent = {i: i for i in items}

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def read_classes(label_path: Path) -> list[int]:
    if not label_path.exists():
        return []
    ids = []
    for line in label_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.split()
        if parts:
            ids.append(int(float(parts[0])))
    return ids


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--test", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--hamming", type=int, default=4,
                    help="max differing hash bits to call two images near-duplicates")
    args = ap.parse_args()

    root = Path(args.folder)
    img_dir, lab_dir = root / "images", root / "labels"
    if not img_dir.is_dir() or not lab_dir.is_dir():
        print("Expected images/ and labels/ inside", root)
        return 1
    images = sorted(img_dir.glob("*.jpg"))
    if not images:
        print("No .jpg images found")
        return 1

    lines: list[str] = []

    def out(msg=""):
        print(msg)
        lines.append(msg)

    # 1. group by source name
    uf = UnionFind(images)
    by_key = defaultdict(list)
    for img in images:
        by_key[source_key(img.stem)].append(img)
    for members in by_key.values():
        for other in members[1:]:
            uf.union(members[0], other)
    name_groups = len({uf.find(i) for i in images})

    # 2. merge near-duplicate pictures
    hashes = [dhash(p) for p in images]
    merged_pairs = 0
    for i in range(len(images)):
        for j in range(i + 1, len(images)):
            if (hashes[i] ^ hashes[j]).bit_count() <= args.hamming:
                if uf.find(images[i]) != uf.find(images[j]):
                    merged_pairs += 1
                uf.union(images[i], images[j])

    groups = defaultdict(list)
    for img in images:
        groups[uf.find(img)].append(img)

    out(f"Images                          : {len(images)}")
    out(f"Groups by source name           : {name_groups}")
    out(f"Extra merges (near-duplicates)  : {merged_pairs}")
    out(f"Final groups                    : {len(groups)}")
    biggest = sorted(groups.values(), key=len, reverse=True)[:3]
    out(f"Largest groups (images)         : {[len(g) for g in biggest]}")

    # class counts per image and per group
    img_classes = {img: read_classes(lab_dir / f"{img.stem}.txt") for img in images}
    total = Counter(c for cl in img_classes.values() for c in cl)
    group_counts = {g: Counter(c for img in members for c in img_classes[img])
                    for g, members in groups.items()}

    ratios = {"train": 1 - args.val - args.test, "val": args.val, "test": args.test}
    target = {s: {c: total[c] * r for c in total} for s, r in ratios.items()}
    current = {s: Counter() for s in ratios}
    img_target = {s: len(images) * r for s, r in ratios.items()}
    img_current = Counter()

    rng = random.Random(args.seed)
    keys = list(groups)
    rng.shuffle(keys)
    keys.sort(key=lambda g: (min((total[c] for c in group_counts[g]), default=10**9),
                             -len(groups[g])))

    assignment = {}
    for g in keys:
        best, best_score = "train", float("-inf")
        for s in ratios:
            score = sum((target[s][c] - current[s][c]) / max(total[c], 1)
                        for c in group_counts[g])
            score += 0.5 * (img_target[s] - img_current[s]) / len(images)
            if score > best_score:
                best, best_score = s, score
        assignment[g] = best
        current[best].update(group_counts[g])
        img_current[best] += len(groups[g])

    # write split files
    out_dir = PROJECT_ROOT / "data" / "splits" / root.name
    out_dir.mkdir(parents=True, exist_ok=True)
    members_by_split = {s: [] for s in ratios}
    for g, s in assignment.items():
        members_by_split[s].extend(groups[g])
    for s, members in members_by_split.items():
        paths = sorted(p.resolve().as_posix() for p in members)
        (out_dir / f"{s}.txt").write_text("\n".join(paths) + "\n", encoding="utf-8")

    # leakage self-check: no group appears in two splits
    seen = {}
    for s, members in members_by_split.items():
        for p in members:
            gid = uf.find(p)
            if seen.setdefault(gid, s) != s:
                out("LEAK DETECTED: a group spans two splits")
                return 2

    out("\n--- Images per split ---")
    for s in ratios:
        out(f"{s:<6} {len(members_by_split[s]):>5}")

    out("\n--- Boxes per class per split ---")
    out(f"{'class':<7}{'train':>7}{'val':>7}{'test':>7}{'total':>8}")
    warn = []
    for c in sorted(total):
        row = [current[s][c] for s in ("train", "val", "test")]
        out(f"{c:<7}{row[0]:>7}{row[1]:>7}{row[2]:>7}{total[c]:>8}")
        if row[1] == 0 or row[2] == 0:
            warn.append(c)
    if warn:
        out(f"\nWARNING: classes with no val or test boxes: {warn}")
        out("Merge or drop these classes before training; their results cannot be measured.")

    biggest_group = max(groups.values(), key=len)
    out(f"\nLargest group ({len(biggest_group)} images) went to: "
        f"{assignment[uf.find(biggest_group[0])]}")
    out(f"\nSplit lists saved in {out_dir}")

    report = PROJECT_ROOT / "outputs" / "reports" / f"split_{root.name}.txt"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join(lines), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())