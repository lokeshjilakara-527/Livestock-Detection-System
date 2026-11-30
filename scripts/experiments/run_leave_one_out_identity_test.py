
"""
LiveStock - Leave-One-Out Animal Identification Test

Tests:
1. Whole-body identification
2. Face/head identification

Uses only experimental embeddings.
Does not modify original registrations, embeddings,
database records, model weights, or live detection code.
"""

from pathlib import Path
import csv
from itertools import combinations
import numpy as np

ROOT = Path(__file__).resolve().parent

RUN_DIR = (
    ROOT
    / "outputs"
    / "combined_identity_test"
    / "embeddings"
    / "run_20261104_222005"
)

MANIFEST = RUN_DIR / "embedding_manifest.csv"

OUTPUT_DIR = RUN_DIR / "leave_one_out_test"

ANIMAL_IDS = [
    "COW002",
    "COW369",
    "SHEEP001"
]

MODALITIES = [
    "whole_body",
    "face"
]

TOP_K = 3


def load_manifest():

    if not MANIFEST.exists():
        raise FileNotFoundError(
            f"Manifest not found: {MANIFEST}"
        )

    with open(
        MANIFEST,
        "r",
        newline="",
        encoding="utf-8"
    ) as file:

        return list(csv.DictReader(file))


def load_embeddings(modality, animal_id, manifest_rows):

    file_path = (
        RUN_DIR
        / modality
        / f"{animal_id}_embeddings.npy"
    )

    if not file_path.exists():
        raise FileNotFoundError(file_path)

    embeddings = np.load(
        file_path,
        allow_pickle=False
    )

    matching_rows = [
        row for row in manifest_rows
        if row["modality"] == modality
        and row["animal_id"] == animal_id
    ]

    if embeddings.ndim != 2:
        raise ValueError(
            f"Invalid embedding dimensions: {file_path}"
        )

    if embeddings.shape[1] != 2048:
        raise ValueError(
            f"Expected 2048 dimensions: {file_path}"
        )

    if len(matching_rows) != len(embeddings):
        raise ValueError(
            f"Manifest count mismatch: {animal_id}"
        )

    if not np.isfinite(embeddings).all():
        raise ValueError(
            f"Invalid numerical values: {file_path}"
        )

    # Normalize embeddings safely.
    norms = np.linalg.norm(
        embeddings,
        axis=1,
        keepdims=True
    )

    if np.any(norms <= 1e-12):
        raise ValueError(
            f"Zero-length embedding: {file_path}"
        )

    embeddings = embeddings / norms

    filenames = [
        row["source_filename"]
        for row in matching_rows
    ]

    return embeddings.astype(np.float32), filenames


def calculate_score(query, gallery):

    similarities = gallery @ query

    k = min(TOP_K, len(similarities))

    top_scores = np.sort(similarities)[-k:]

    return float(np.mean(top_scores))


def main():

    print("\nLiveStock Leave-One-Out Identification Test")

    print("Embedding folder:")
    print(RUN_DIR)

    if not RUN_DIR.exists():
        raise FileNotFoundError(RUN_DIR)

    if OUTPUT_DIR.exists():
        raise FileExistsError(
            "Output folder already exists. "
            "The script will not overwrite previous results:\n"
            f"{OUTPUT_DIR}"
        )

    manifest_rows = load_manifest()

    data = {}

    # Load all embeddings.
    for modality in MODALITIES:

        data[modality] = {}

        for animal_id in ANIMAL_IDS:

            matrix, filenames = load_embeddings(
                modality,
                animal_id,
                manifest_rows
            )

            data[modality][animal_id] = (
                matrix,
                filenames
            )

            print(
                f"{modality:10s} "
                f"{animal_id:8s}: "
                f"{len(matrix)} images"
            )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=False
    )

    prediction_rows = []
    summary_rows = []

    # Perform leave-one-out testing.
    for modality in MODALITIES:

        modality_results = []

        for true_id in ANIMAL_IDS:

            query_matrix, query_filenames = (
                data[modality][true_id]
            )

            for query_index, query in enumerate(
                query_matrix
            ):

                candidate_scores = {}

                for candidate_id in ANIMAL_IDS:

                    gallery_matrix, _ = (
                        data[modality][candidate_id]
                    )

                    # Exclude query from its own gallery.
                    if candidate_id == true_id:

                        gallery = np.delete(
                            gallery_matrix,
                            query_index,
                            axis=0
                        )

                    else:
                        gallery = gallery_matrix

                    if len(gallery) == 0:

                        candidate_scores[
                            candidate_id
                        ] = float("-inf")

                        continue

                    score = calculate_score(
                        query,
                        gallery
                    )

                    candidate_scores[
                        candidate_id
                    ] = score

                ranked = sorted(
                    candidate_scores.items(),
                    key=lambda item: item[1],
                    reverse=True
                )

                predicted_id, best_score = ranked[0]

                second_id, second_score = ranked[1]

                margin = best_score - second_score

                correct = predicted_id == true_id

                result = {
                    "modality": modality,
                    "actual_id": true_id,
                    "query_image": query_filenames[
                        query_index
                    ],
                    "predicted_id": predicted_id,
                    "correct": correct,
                    "best_score": best_score,
                    "second_best_id": second_id,
                    "second_best_score": second_score,
                    "margin": margin,
                    "score_COW002": candidate_scores[
                        "COW002"
                    ],
                    "score_COW369": candidate_scores[
                        "COW369"
                    ],
                    "score_SHEEP001": candidate_scores[
                        "SHEEP001"
                    ]
                }

                prediction_rows.append(result)

                modality_results.append(result)

        # Per-animal summary.
        for animal_id in ANIMAL_IDS:

            animal_results = [
                row for row in modality_results
                if row["actual_id"] == animal_id
            ]

            total = len(animal_results)

            if total == 0:
                continue

            correct_count = sum(
                row["correct"]
                for row in animal_results
            )

            margins = [
                row["margin"]
                for row in animal_results
            ]

            summary_rows.append({
                "modality": modality,
                "animal_id": animal_id,
                "total_queries": total,
                "correct": correct_count,
                "incorrect": total - correct_count,
                "diagnostic_recall_percent": (
                    correct_count / total * 100
                ),
                "mean_margin": float(
                    np.mean(margins)
                ),
                "minimum_margin": float(
                    np.min(margins)
                )
            })

    # Save detailed predictions.
    prediction_file = (
        OUTPUT_DIR
        / "leave_one_out_predictions.csv"
    )

    with open(
        prediction_file,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        fields = list(prediction_rows[0].keys())

        writer = csv.DictWriter(
            file,
            fieldnames=fields
        )

        writer.writeheader()

        writer.writerows(prediction_rows)

    # Save summary.
    summary_file = (
        OUTPUT_DIR
        / "leave_one_out_summary.csv"
    )

    with open(
        summary_file,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        fields = list(summary_rows[0].keys())

        writer = csv.DictWriter(
            file,
            fieldnames=fields
        )

        writer.writeheader()

        writer.writerows(summary_rows)

    # Print results.
    print("\n========== RESULTS ==========")

    for row in summary_rows:

        print(
            f"\n{row['modality']} | "
            f"{row['animal_id']}"
        )

        print(
            f"Correct: "
            f"{row['correct']}/"
            f"{row['total_queries']}"
        )

        print(
            f"Diagnostic recall: "
            f"{row['diagnostic_recall_percent']:.2f}%"
        )

        print(
            f"Mean margin: "
            f"{row['mean_margin']:.4f}"
        )

    print("\n========== SAVED FILES ==========")

    print(prediction_file)

    print(summary_file)

    print("\nSUCCESS!")

    print(
        "No original registrations, embeddings, "
        "database records or model weights were modified."
    )

    print(
        "\nNote: This is a reference-set diagnostic, "
        "not independent validation accuracy."
    )


if __name__ == "__main__":
    main()
