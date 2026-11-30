
from pathlib import Path
from PIL import Image
import hashlib
import numpy as np
import cv2

ROOT = Path(__file__).resolve().parents[1]

FOLDERS = [
    ROOT / "data" / "registered",
    ROOT / "data" / "registration_photos",
]

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def sha256(path):
    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(65536), b""):
            digest.update(chunk)

    return digest.hexdigest()


def difference_hash(path):
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)

    if image is None:
        return None

    resized = cv2.resize(image, (9, 8))
    difference = resized[:, 1:] > resized[:, :-1]

    return difference.flatten()


def hamming_distance(hash1, hash2):
    return int(np.count_nonzero(hash1 != hash2))


images = []

for folder in FOLDERS:
    if not folder.exists():
        continue

    for path in folder.rglob("*"):
        if path.is_file() and path.suffix.lower() in EXTENSIONS:
            images.append(path)

print(f"\nTotal images scanned: {len(images)}")

exact_groups = {}

for path in images:
    digest = sha256(path)
    exact_groups.setdefault(digest, []).append(path)

print("\n========== EXACT DUPLICATES ==========")

found_exact = False

for group in exact_groups.values():
    if len(group) > 1:
        found_exact = True
        print("\nDuplicate group:")

        for path in group:
            print(" ", path.relative_to(ROOT))

if not found_exact:
    print("No exact duplicates found.")

print("\n========== VISUALLY SIMILAR IMAGES ==========")

hashes = {}

for path in images:
    hashes[path] = difference_hash(path)

found_similar = False

for i, path1 in enumerate(images):
    hash1 = hashes[path1]

    if hash1 is None:
        continue

    for path2 in images[i + 1:]:
        hash2 = hashes[path2]

        if hash2 is None:
            continue

        distance = hamming_distance(hash1, hash2)

        if distance <= 5:
            found_similar = True
            print(f"\nSimilarity distance: {distance}")
            print(" ", path1.relative_to(ROOT))
            print(" ", path2.relative_to(ROOT))

if not found_similar:
    print("No highly similar pairs found by this initial test.")

print("\nDuplicate inspection completed.")
print("No original images or registrations were modified.")
