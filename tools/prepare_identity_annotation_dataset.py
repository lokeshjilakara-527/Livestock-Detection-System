
from pathlib import Path
from datetime import datetime
import hashlib
import csv
import shutil

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent.parent

OUTPUT_ROOT = (
    ROOT / "outputs" / "identity_v2" /
    f"annotation_candidates_{datetime.now():%Y%m%d_%H%M%S}"
)

SUPPORTED = {".jpg", ".jpeg", ".png", ".bmp"}

# Conservative similarity threshold.
# Lower means fewer images are treated as duplicates.
PHASH_THRESHOLD = 3


def sha256_file(path):
    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def calculate_phash(path):
    image = cv2.imread(str(path))

    if image is None:
        return None

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (32, 32))

    dct = cv2.dct(np.float32(resized))
    block = dct[:8, :8]

    values = block.flatten()
    median = np.median(values[1:])

    bits = values > median

    result = 0
    for bit in bits:
        result = (result << 1) | int(bit)

    return result


def hamming_distance(hash_a, hash_b):
    return (hash_a ^ hash_b).bit_count()


def get_sources(animal_id):
    sources = []

    registered = ROOT / "data" / "registered" / animal_id

    if registered.exists():
        sources.append(("registered", registered))

    staging = ROOT / "data" / "identity_v2" / "staging" / animal_id

    if staging.exists():
        sources.append(("staging", staging))

    video_root = (
        ROOT / "data" / "identity_v2" /
        "extracted_videos" / animal_id
    )

    if video_root.exists():
        sessions = sorted(
            [p for p in video_root.iterdir() if p.is_dir()],
            key=lambda p: p.name
        )

        # Use the newest extraction session only.
        if sessions:
            latest_session = sessions[-1]
            sources.append(("latest_video", latest_session))

    return sources


def collect_images(animal_id):
    images = []

    for source_type, folder in get_sources(animal_id):
        for path in sorted(folder.rglob("*")):
            if path.is_file() and path.suffix.lower() in SUPPORTED:
                images.append((source_type, path))

    return images


def prepare_animal(animal_id):
    print(f"\nProcessing {animal_id}")

    images = collect_images(animal_id)

    if not images:
        print("No images found.")
        return []

    destination = OUTPUT_ROOT / animal_id
    destination.mkdir(parents=True, exist_ok=True)

    retained_hashes = set()
    retained_phashes = []
    records = []

    kept = 0
    duplicates = 0
    invalid = 0

    for source_type, source in images:
        try:
            file_hash = sha256_file(source)
            perceptual_hash = calculate_phash(source)

            if perceptual_hash is None:
                invalid += 1
                records.append([
                    animal_id, str(source), source_type,
                    "invalid_image", ""
                ])
                continue

            if file_hash in retained_hashes:
                duplicates += 1
                records.append([
                    animal_id, str(source), source_type,
                    "exact_duplicate", ""
                ])
                continue

            similar_to = None

            for previous_path, previous_hash in retained_phashes:
                distance = hamming_distance(
                    perceptual_hash, previous_hash
                )

                if distance <= PHASH_THRESHOLD:
                    similar_to = previous_path
                    break

            if similar_to is not None:
                duplicates += 1
                records.append([
                    animal_id, str(source), source_type,
                    "visually_similar", str(similar_to)
                ])
                continue

            kept += 1

            filename = f"{animal_id}_{kept:04d}{source.suffix.lower()}"
            target = destination / filename

            shutil.copy2(source, target)

            retained_hashes.add(file_hash)
            retained_phashes.append((source, perceptual_hash))

            records.append([
                animal_id, str(source), source_type,
                "retained", str(target)
            ])

        except Exception as error:
            invalid += 1
            records.append([
                animal_id, str(source), source_type,
                f"error: {error}", ""
            ])

    print(f"Images discovered: {len(images)}")
    print(f"Retained candidates: {kept}")
    print(f"Duplicates skipped: {duplicates}")
    print(f"Invalid/error images: {invalid}")
    print(f"Candidate folder: {destination}")

    return records


def main():
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    all_records = []

    for animal_id in ["COW002", "COW369"]:
        all_records.extend(prepare_animal(animal_id))

    csv_path = OUTPUT_ROOT / "identity_dataset_audit.csv"

    with open(csv_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        writer.writerow([
            "animal_id",
            "source_path",
            "source_type",
            "status",
            "retained_path_or_duplicate_reference"
        ])

        writer.writerows(all_records)

    print("\n========================================")
    print("DATASET PREPARATION COMPLETED")
    print("========================================")
    print(f"Output: {OUTPUT_ROOT}")
    print(f"Audit CSV: {csv_path}")
    print("\nOriginal registrations and embeddings were not modified.")


if __name__ == "__main__":
    main()
