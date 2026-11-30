"""
Generate isolated experimental ResNet50 embeddings for LiveStock.

Reads only experimental crops and src.identification.embedding_extractor.
Writes a new timestamped run folder under:
outputs/combined_identity_test/embeddings/

Does NOT modify data/registered, original embeddings, database, or model weights.
"""

from pathlib import Path
from datetime import datetime
import csv
import sys

import cv2
import numpy as np

from src.identification.embedding_extractor import EmbeddingExtractor, resolve_device

ROOT = Path(__file__).resolve().parent
BASE = ROOT / "outputs" / "combined_identity_test"

# Device can be overridden: set EMBEDDING_DEVICE=cpu or cuda:0 in PowerShell.
import os
DEVICE_REQUEST = os.environ.get("EMBEDDING_DEVICE", "cuda:0")
DEVICE = resolve_device(DEVICE_REQUEST)

# Whole-body sources:
# - COW002 and COW369: curated clean YOLO crops.
# - SHEEP001: manually verified crops of the green-marked target sheep.
WHOLE_BODY_SOURCES = {
    "COW002": {
        "animal_name": "King",
        "folder": BASE / "whole_body" / "clean_reference_crops" / "COW002",
        "pattern": "*.jpg",
    },
    "COW369": {
        "animal_name": "Laxman",
        "folder": BASE / "whole_body" / "clean_reference_crops" / "COW369",
        "pattern": "*.jpg",
    },
    "SHEEP001": {
        "animal_name": "Sheep_1",
        "folder": (
            BASE / "whole_body" / "manual_verified" / "SHEEP001"
            / "manual_crop_20261104_203547" / "crops"
        ),
        "pattern": "ref_*_SHEEP001.jpg",
    },
}

# Face sources deliberately select only the reviewed crop folders.
# King: improved v2 crops only; excludes earlier loose crops and previews.
# Laxman: six reviewed face crops.
# Sheep_1: face_v2 crops only; excludes the old whole-body crop.
FACE_SOURCES = {
    "COW002": {
        "animal_name": "King",
        "folder": (
            BASE / "face_muzzle" / "manual_verified" / "COW002"
            / "improved_crops" / "crops"
        ),
        "pattern": "*_face_v2.jpg",
    },
    "COW369": {
        "animal_name": "Laxman",
        "folder": BASE / "face_muzzle" / "manual_verified" / "COW369" / "crops",
        "pattern": "*_Laxman_face.jpg",
    },
    "SHEEP001": {
        "animal_name": "Sheep_1",
        "folder": BASE / "face_muzzle" / "manual_verified" / "SHEEP001" / "crops",
        "pattern": "*_SHEEP001_face_v2.jpg",
    },
}

def collect_jobs(source_map, modality):
    jobs = []
    for animal_id, info in source_map.items():
        folder = info["folder"]
        if not folder.is_dir():
            raise FileNotFoundError(
                f"Required {modality} folder is missing for {animal_id}:\n{folder}"
            )
        files = sorted(p for p in folder.glob(info["pattern"]) if p.is_file())
        if not files:
            raise FileNotFoundError(
                f"No {modality} images found for {animal_id}:\n"
                f"Folder: {folder}\nPattern: {info['pattern']}"
            )
        for path in files:
            jobs.append({
                "modality": modality,
                "animal_id": animal_id,
                "animal_name": info["animal_name"],
                "source_file": path,
            })
    return jobs

def main():
    print("LiveStock isolated embedding generation")
    print(f"Requested device: {DEVICE_REQUEST}")
    print(f"Resolved device:  {DEVICE}")
    print("Embedding size:   2048")
    print("Preprocessing:    existing EmbeddingExtractor.embed_bgr")
    print()

    jobs = collect_jobs(WHOLE_BODY_SOURCES, "whole_body")
    jobs += collect_jobs(FACE_SOURCES, "face")

    # Unique run folder prevents accidental overwrite of any previous experiment.
    run_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_root = BASE / "embeddings" / f"run_{run_stamp}"
    if output_root.exists():
        raise FileExistsError(
            f"Output run folder already exists; refusing to overwrite:\n{output_root}"
        )

    # Validate all input files before loading the network or writing any output.
    valid_jobs = []
    failures = []
    for job in jobs:
        image = cv2.imread(str(job["source_file"]))
        if image is None:
            failures.append((job, "cv2.imread returned None"))
            continue
        if image.ndim != 3 or image.shape[2] != 3 or image.size == 0:
            failures.append((job, f"Invalid image shape: {image.shape}"))
            continue
        if image.shape[0] < 16 or image.shape[1] < 16:
            failures.append((job, f"Image too small: {image.shape}"))
            continue
        job["image_shape"] = image.shape
        valid_jobs.append(job)

    if failures:
        print("Input validation failures:")
        for job, reason in failures:
            print(f" - {job['animal_id']} | {job['source_file'].name}: {reason}")
        print("Stopping before output creation. Fix/inspect these inputs first.")
        sys.exit(2)

    print("Input image counts:")
    for modality in ("whole_body", "face"):
        print(f"  {modality}:")
        for animal_id in ("COW002", "COW369", "SHEEP001"):
            count = sum(
                1 for j in valid_jobs
                if j["modality"] == modality and j["animal_id"] == animal_id
            )
            print(f"    {animal_id}: {count}")
    print(f"Total images: {len(valid_jobs)}")
    print("\nLoading ResNet50 extractor...")

    extractor = EmbeddingExtractor(device=DEVICE)
    print(f"Extractor device: {extractor.device}")

    # Create output only after input validation and extractor initialization.
    output_root.mkdir(parents=True, exist_ok=False)
    rows = []
    vectors = {"whole_body": {}, "face": {}}

    for index, job in enumerate(valid_jobs, start=1):
        image = cv2.imread(str(job["source_file"]))
        vector = extractor.embed_bgr(image)

        if vector.shape != (2048,):
            raise RuntimeError(
                f"Unexpected vector shape for {job['source_file']}: {vector.shape}"
            )
        if not np.isfinite(vector).all():
            raise RuntimeError(
                f"Non-finite values in embedding for {job['source_file']}"
            )

        norm = float(np.linalg.norm(vector))
        if not np.isclose(norm, 1.0, atol=1e-4):
            raise RuntimeError(
                f"Embedding norm is not approximately 1 for "
                f"{job['source_file']}: {norm}"
            )

        modality = job["modality"]
        animal_id = job["animal_id"]
        vectors[modality].setdefault(animal_id, []).append(vector)

        rows.append({
            "modality": modality,
            "animal_id": animal_id,
            "animal_name": job["animal_name"],
            "source_filename": job["source_file"].name,
            "source_path": str(job["source_file"].relative_to(ROOT)),
            "embedding_dimension": int(vector.shape[0]),
            "l2_norm": norm,
            "device": extractor.device,
            "extractor": "ResNet50_ImageNet_EmbeddingExtractor",
            "preprocessing": "BGR_to_RGB_ImageOps_pad_224_ImageNet_normalization",
        })

        print(
            f"[{index:02d}/{len(valid_jobs)}] "
            f"{modality:10s} {animal_id:8s} "
            f"{job['source_file'].name} | norm={norm:.6f}"
        )

    # Store one file per modality and animal ID; no original path is used.
    for modality, animal_map in vectors.items():
        modality_dir = output_root / modality
        modality_dir.mkdir(parents=True, exist_ok=True)
        for animal_id, items in animal_map.items():
            matrix = np.stack(items).astype(np.float32)
            out_file = modality_dir / f"{animal_id}_embeddings.npy"
            np.save(out_file, matrix, allow_pickle=False)
            print(f"Saved {out_file.relative_to(ROOT)} shape={matrix.shape}")

    manifest_path = output_root / "embedding_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary_path = output_root / "embedding_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        fields = ["modality", "animal_id", "animal_name", "image_count",
                  "embedding_dimension", "output_file"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for modality, animal_map in vectors.items():
            for animal_id, items in animal_map.items():
                writer.writerow({
                    "modality": modality,
                    "animal_id": animal_id,
                    "animal_name": next(
                        j["animal_name"] for j in valid_jobs
                        if j["animal_id"] == animal_id
                    ),
                    "image_count": len(items),
                    "embedding_dimension": 2048,
                    "output_file": (
                        f"{modality}/{animal_id}_embeddings.npy"
                    ),
                })

    print("\nSUCCESS")
    print(f"Output folder: {output_root}")
    print(f"Manifest:     {manifest_path}")
    print(f"Summary:      {summary_path}")
    print("All embeddings are 2048-D, finite, float32 and L2-normalized.")
    print("Original registrations, embeddings, DB records and model weights were not modified.")

if __name__ == "__main__":
    main()
