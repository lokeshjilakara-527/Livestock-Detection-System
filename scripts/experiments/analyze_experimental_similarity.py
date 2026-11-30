"""
Analyze isolated LiveStock embeddings with cosine similarity.

Reads only the timestamped experimental embedding run and its manifest.
Writes CSV reports into a NEW similarity_analysis folder.
Does not modify registrations, original embeddings, database, model weights,
or the generated embedding .npy files.
"""

from pathlib import Path
import csv
from itertools import combinations, product

import numpy as np

ROOT = Path(__file__).resolve().parent
RUN_DIR = (
    ROOT / "outputs" / "combined_identity_test" / "embeddings"
    / "run_20261104_222005"
)
MANIFEST = RUN_DIR / "embedding_manifest.csv"
OUT_DIR = RUN_DIR / "similarity_analysis"

ANIMAL_IDS = ("COW002", "COW369", "SHEEP001")
MODALITIES = ("whole_body", "face")


def load_manifest():
    if not MANIFEST.is_file():
        raise FileNotFoundError(f"Manifest not found:\n{MANIFEST}")
    rows = []
    with MANIFEST.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return rows


def load_vectors(modality, animal_id, manifest_rows):
    path = RUN_DIR / modality / f"{animal_id}_embeddings.npy"
    if not path.is_file():
        raise FileNotFoundError(f"Embedding file not found:\n{path}")

    matrix = np.load(path, allow_pickle=False)
    if matrix.ndim != 2 or matrix.shape[1] != 2048:
        raise ValueError(f"Unexpected shape in {path}: {matrix.shape}")
    if not np.isfinite(matrix).all():
        raise ValueError(f"Non-finite values in {path}")

    matching = [
        row for row in manifest_rows
        if row["modality"] == modality and row["animal_id"] == animal_id
    ]
    if len(matching) != matrix.shape[0]:
        raise ValueError(
            f"Manifest count ({len(matching)}) does not match matrix "
            f"count ({matrix.shape[0]}) for {modality}/{animal_id}"
        )

    # Manifest order matches the sorted image order used during generation.
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if np.any(norms <= 1e-12):
        raise ValueError(f"Zero-length embedding in {path}")
    matrix = matrix / norms
    filenames = [row["source_filename"] for row in matching]
    return matrix.astype(np.float32), filenames


def main():
    print("LiveStock experimental cosine-similarity analysis")
    print(f"Input run: {RUN_DIR}")

    if not RUN_DIR.is_dir():
        raise FileNotFoundError(f"Embedding run folder not found:\n{RUN_DIR}")
    if OUT_DIR.exists():
        raise FileExistsError(
            f"Refusing to overwrite an existing analysis folder:\n{OUT_DIR}\n"
            "Rename the old analysis folder or choose a new output path."
        )

    manifest_rows = load_manifest()
    data = {}

    for modality in MODALITIES:
        data[modality] = {}
        for animal_id in ANIMAL_IDS:
            matrix, filenames = load_vectors(
                modality, animal_id, manifest_rows
            )
            data[modality][animal_id] = (matrix, filenames)
            print(
                f"{modality:10s} {animal_id:8s}: "
                f"{matrix.shape[0]} vectors"
            )

    OUT_DIR.mkdir(parents=True, exist_ok=False)

    pair_rows = []
    summary_rows = []

    for modality in MODALITIES:
        # Same-animal comparisons: all unique pairs, never self-comparisons.
        for animal_id in ANIMAL_IDS:
            matrix, filenames = data[modality][animal_id]
            if len(matrix) < 2:
                continue
            sim = matrix @ matrix.T
            values = []
            for i, j in combinations(range(len(matrix)), 2):
                score = float(sim[i, j])
                values.append(score)
                pair_rows.append({
                    "modality": modality,
                    "comparison": "same_animal",
                    "animal_id_a": animal_id,
                    "animal_id_b": animal_id,
                    "image_a": filenames[i],
                    "image_b": filenames[j],
                    "cosine_similarity": score,
                })
            summary_rows.append({
                "modality": modality,
                "comparison": "same_animal",
                "animal_id_a": animal_id,
                "animal_id_b": animal_id,
                "pair_count": len(values),
                "mean": float(np.mean(values)),
                "median": float(np.median(values)),
                "minimum": float(np.min(values)),
                "maximum": float(np.max(values)),
            })

        # Different-animal comparisons, including same-species cows.
        for id_a, id_b in combinations(ANIMAL_IDS, 2):
            mat_a, files_a = data[modality][id_a]
            mat_b, files_b = data[modality][id_b]
            sim = mat_a @ mat_b.T
            values = []
            for i, j in product(range(len(mat_a)), range(len(mat_b))):
                score = float(sim[i, j])
                values.append(score)
                pair_rows.append({
                    "modality": modality,
                    "comparison": "different_animals",
                    "animal_id_a": id_a,
                    "animal_id_b": id_b,
                    "image_a": files_a[i],
                    "image_b": files_b[j],
                    "cosine_similarity": score,
                })
            summary_rows.append({
                "modality": modality,
                "comparison": "different_animals",
                "animal_id_a": id_a,
                "animal_id_b": id_b,
                "pair_count": len(values),
                "mean": float(np.mean(values)),
                "median": float(np.median(values)),
                "minimum": float(np.min(values)),
                "maximum": float(np.max(values)),
            })

    pair_path = OUT_DIR / "pairwise_cosine_similarities.csv"
    with pair_path.open("w", newline="", encoding="utf-8") as f:
        fields = [
            "modality", "comparison", "animal_id_a", "animal_id_b",
            "image_a", "image_b", "cosine_similarity",
        ]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(pair_rows)

    summary_path = OUT_DIR / "similarity_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        fields = [
            "modality", "comparison", "animal_id_a", "animal_id_b",
            "pair_count", "mean", "median", "minimum", "maximum",
        ]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary_rows)

    print("\nSUMMARY")
    for row in summary_rows:
        print(
            f"{row['modality']:10s} {row['comparison']:17s} "
            f"{row['animal_id_a']} vs {row['animal_id_b']} | "
            f"n={row['pair_count']:4d} "
            f"mean={row['mean']:.4f} "
            f"median={row['median']:.4f} "
            f"range={row['minimum']:.4f}..{row['maximum']:.4f}"
        )

    print("\nSUCCESS")
    print(f"Pairwise details: {pair_path}")
    print(f"Summary report:   {summary_path}")
    print(
        "\nInterpretation warning: these are reference-set diagnostics, "
        "not recognition accuracy. Similarity thresholds must not be "
        "selected from this report alone."
    )


if __name__ == "__main__":
    main()
