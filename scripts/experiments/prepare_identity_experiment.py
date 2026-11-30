
from pathlib import Path
import csv
import hashlib
import shutil
import cv2

# Original registered images: READ ONLY
SOURCE = Path("data/registered")

# Experimental workspace
OUTPUT = Path("outputs/combined_identity_test")

ANIMALS = {
    "COW002": "King",
    "COW369": "Laxman",
    "SHEEP001": "Sheep_1",
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

def sha256_file(path):
    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def prepare_folder(feature):
    for animal_id in ANIMALS:
        (OUTPUT / feature / "reference_images" / animal_id).mkdir(
            parents=True, exist_ok=True
        )


def main():
    # Create isolated experimental folders.
    folders = [
        "whole_body",
        "face_muzzle",
        "embeddings",
        "reports",
    ]

    for folder in folders:
        (OUTPUT / folder).mkdir(parents=True, exist_ok=True)

    prepare_folder("whole_body")
    prepare_folder("face_muzzle")

    manifest = []
    hash_groups = {}

    for animal_id, animal_name in ANIMALS.items():
        source_folder = SOURCE / animal_id

        if not source_folder.is_dir():
            print(f"[WARNING] Missing folder: {source_folder}")
            continue

        images = sorted(
            p for p in source_folder.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )

        print(f"\n{animal_id} - {animal_name}: {len(images)} images")

        for source_image in images:
            image = cv2.imread(str(source_image))

            if image is None:
                print(f"[INVALID IMAGE] {source_image.name}")
                continue

            height, width = image.shape[:2]
            file_hash = sha256_file(source_image)

            hash_groups.setdefault(file_hash, []).append(
                f"{animal_id}/{source_image.name}"
            )

            row = {
                "animal_id": animal_id,
                "animal_name": animal_name,
                "filename": source_image.name,
                "width": width,
                "height": height,
                "bytes": source_image.stat().st_size,
                "sha256": file_hash,
                "whole_body_copy": "",
                "face_muzzle_source_copy": "",
                "image_status": "valid",
            }

            # Create two independent copies.
            destinations = [
                OUTPUT / "whole_body" / "reference_images"
                / animal_id / source_image.name,

                OUTPUT / "face_muzzle" / "reference_images"
                / animal_id / source_image.name,
            ]

            for destination in destinations:
                destination.parent.mkdir(parents=True, exist_ok=True)

                if destination.exists():
                    if sha256_file(destination) != file_hash:
                        raise RuntimeError(
                            f"Existing experimental file differs: {destination}. "
                            "Nothing was overwritten."
                        )
                else:
                    shutil.copy2(source_image, destination)

                if "whole_body" in str(destination):
                    row["whole_body_copy"] = str(destination)
                else:
                    row["face_muzzle_source_copy"] = str(destination)

            manifest.append(row)

            print(
                f"  [COPIED] {source_image.name} "
                f"({width}x{height})"
            )

    # Save an audit report.
    report_path = OUTPUT / "reports" / "reference_image_manifest.csv"

    if manifest:
        with open(report_path, "w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(
                file,
                fieldnames=list(manifest[0].keys())
            )
            writer.writeheader()
            writer.writerows(manifest)

    duplicate_path = OUTPUT / "reports" / "exact_duplicate_images.txt"

    with open(duplicate_path, "w", encoding="utf-8") as file:
        for file_hash, paths in hash_groups.items():
            if len(paths) > 1:
                file.write(f"SHA256: {file_hash}\n")
                for path in paths:
                    file.write(f"  {path}\n")
                file.write("\n")

    print("\n========== EXPERIMENT PREPARATION ==========")
    print("Valid source images:", len(manifest))
    print("Animals:", len(ANIMALS))
    print("Reference manifest:", report_path)
    print("Exact duplicate report:", duplicate_path)
    print("Original registrations were not modified.")
    print("Existing embeddings were not modified.")
    print("No model weights or database records were changed.")


if __name__ == "__main__":
    main()
