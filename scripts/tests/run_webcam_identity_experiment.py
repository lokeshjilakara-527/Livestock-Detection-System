
"""
LiveStock - Isolated Webcam Identity Experiment

Read-only experiment:
- Uses existing experimental whole-body embeddings.
- Uses existing YOLO model and ResNet50 embedding extractor.
- Does not modify registrations, original embeddings, database or weights.
- Saves results in a new timestamped experiment folder.

Press Q to stop the webcam.
"""

from pathlib import Path
from datetime import datetime
import csv

import cv2
import numpy as np
from ultralytics import YOLO

from src.identification.embedding_extractor import (
    EmbeddingExtractor,
    resolve_device,
)
from src.utils.config_loader import load_yaml


# --------------------------------------------------
# PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent

MODEL_PATH = (
    ROOT
    / "runs"
    / "combined_livestock_wildlife_v8-2"
    / "weights"
    / "best.pt"
)

EMBEDDING_ROOT = (
    ROOT
    / "outputs"
    / "combined_identity_test"
    / "embeddings"
    / "run_20261104_222005"
)

GALLERY_PATHS = {
    "COW002": EMBEDDING_ROOT / "whole_body" / "COW002_embeddings.npy",
    "COW369": EMBEDDING_ROOT / "whole_body" / "COW369_embeddings.npy",
    "SHEEP001": EMBEDDING_ROOT / "whole_body" / "SHEEP001_embeddings.npy",
}

OUTPUT_ROOT = ROOT / "outputs" / "combined_identity_test"

RUN_NAME = "webcam_run_" + datetime.now().strftime("%Y%m%d_%H%M%S")

OUTPUT_DIR = OUTPUT_ROOT / RUN_NAME


# --------------------------------------------------
# EXPERIMENT SETTINGS
# --------------------------------------------------

CAMERA_INDEX = 0
YOLO_CONFIDENCE = 0.40
IMAGE_SIZE = 640

# Process every fifth frame to reduce workload.
PROCESS_EVERY_N_FRAMES = 5

# Preliminary review settings only.
# These are NOT validated production thresholds.
MIN_SIMILARITY = 0.80
MIN_MARGIN = 0.08

DOMESTIC_CLASSES = {
    "cow",
    "buffalo",
    "goat",
    "sheep",
    "camel",
}

EMBEDDING_SIZE = 2048


# --------------------------------------------------
# LOAD REFERENCE GALLERIES
# --------------------------------------------------

def normalize_rows(matrix):
    matrix = np.asarray(matrix, dtype=np.float32)

    norms = np.linalg.norm(matrix, axis=1, keepdims=True)

    if np.any(norms < 1e-8):
        raise ValueError("Gallery contains a zero-length embedding.")

    return matrix / norms


def load_galleries():

    galleries = {}

    print("\nLoading experimental reference galleries...")

    for animal_id, path in GALLERY_PATHS.items():

        if not path.is_file():
            raise FileNotFoundError(
                f"Reference embedding not found: {path}"
            )

        embeddings = np.load(path, allow_pickle=False)

        if embeddings.ndim != 2:
            raise ValueError(
                f"Invalid embedding shape for {animal_id}: "
                f"{embeddings.shape}"
            )

        if embeddings.shape[1] != EMBEDDING_SIZE:
            raise ValueError(
                f"Unexpected embedding dimension for {animal_id}: "
                f"{embeddings.shape}"
            )

        if not np.isfinite(embeddings).all():
            raise ValueError(
                f"Non-finite embedding values in {animal_id}"
            )

        galleries[animal_id] = normalize_rows(embeddings)

        print(
            f"{animal_id}: "
            f"{len(embeddings)} reference embeddings loaded"
        )

    return galleries


# --------------------------------------------------
# IDENTITY COMPARISON
# --------------------------------------------------

def compare_identity(query_embedding, galleries):

    query = np.asarray(
        query_embedding,
        dtype=np.float32
    ).reshape(-1)

    if query.shape[0] != EMBEDDING_SIZE:
        raise ValueError("Unexpected query embedding dimension.")

    norm = np.linalg.norm(query)

    if norm < 1e-8:
        raise ValueError("Query embedding is zero.")

    query = query / norm

    animal_scores = {}

    for animal_id, gallery in galleries.items():

        similarities = gallery @ query

        # Mean of the three highest reference similarities.
        top_k = min(3, len(similarities))

        top_scores = np.sort(similarities)[-top_k:]

        animal_scores[animal_id] = float(
            np.mean(top_scores)
        )

    ranked = sorted(
        animal_scores.items(),
        key=lambda item: item[1],
        reverse=True
    )

    best_id, best_score = ranked[0]
    second_id, second_score = ranked[1]

    margin = best_score - second_score

    if (
        best_score >= MIN_SIMILARITY
        and margin >= MIN_MARGIN
    ):
        decision = "CANDIDATE"
    else:
        decision = "REVIEW"

    return {
        "predicted_id": best_id,
        "best_score": best_score,
        "second_best_id": second_id,
        "second_best_score": second_score,
        "margin": margin,
        "decision": decision,
        "scores": animal_scores,
    }


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("\n======================================")
    print("LIVESTOCK WEBCAM IDENTITY EXPERIMENT")
    print("======================================")

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"YOLO model not found: {MODEL_PATH}"
        )

    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Output folder already exists: {OUTPUT_DIR}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)

    galleries = load_galleries()

    config = load_yaml("detection.yaml")

    device = resolve_device(config["device"])

    print("\nUsing device:", device)

    print("\nLoading YOLO model...")
    model = YOLO(str(MODEL_PATH))

    print("Loading ResNet50 embedding extractor...")
    extractor = EmbeddingExtractor(device)

    print("\nOpening webcam...")

    camera = cv2.VideoCapture(
        CAMERA_INDEX,
        cv2.CAP_DSHOW
    )

    if not camera.isOpened():
        raise RuntimeError(
            "Cannot open webcam. Check camera permissions "
            "or try another CAMERA_INDEX."
        )

    csv_path = OUTPUT_DIR / "webcam_predictions.csv"

    columns = [
        "timestamp",
        "frame_number",
        "detected_species",
        "detection_confidence",
        "predicted_id",
        "best_score",
        "second_best_id",
        "second_best_score",
        "margin",
        "decision",
        "score_COW002",
        "score_COW369",
        "score_SHEEP001",
    ]

    frame_number = 0
    processed_detections = 0
    saved_rows = 0

    print("\nWebcam is running.")
    print("Press Q to stop.\n")

    try:

        with open(
            csv_path,
            "w",
            newline="",
            encoding="utf-8"
        ) as csv_file:

            writer = csv.DictWriter(
                csv_file,
                fieldnames=columns
            )

            writer.writeheader()

            while True:

                success, frame = camera.read()

                if not success:
                    print("Could not read webcam frame.")
                    break

                frame_number += 1

                if frame_number % PROCESS_EVERY_N_FRAMES == 0:

                    result = model.predict(
                        source=frame,
                        imgsz=IMAGE_SIZE,
                        conf=YOLO_CONFIDENCE,
                        verbose=False
                    )[0]

                    if result.boxes is not None:

                        for box in result.boxes:

                            class_id = int(
                                box.cls[0].item()
                            )

                            class_name = str(
                                model.names[class_id]
                            )

                            if class_name.lower() not in DOMESTIC_CLASSES:
                                continue

                            confidence = float(
                                box.conf[0].item()
                            )

                            x1, y1, x2, y2 = map(
                                int,
                                box.xyxy[0].tolist()
                            )

                            height, width = frame.shape[:2]

                            x1 = max(0, min(x1, width - 1))
                            y1 = max(0, min(y1, height - 1))
                            x2 = max(0, min(x2, width))
                            y2 = max(0, min(y2, height))

                            if x2 <= x1 or y2 <= y1:
                                continue

                            crop = frame[y1:y2, x1:x2]

                            if (
                                crop.size == 0
                                or min(crop.shape[:2]) < 80
                            ):
                                continue

                            try:

                                embedding = extractor.embed_bgr(
                                    crop
                                )

                                identity = compare_identity(
                                    embedding,
                                    galleries
                                )

                            except Exception as error:

                                print(
                                    "Embedding error:",
                                    error
                                )
                                continue

                            processed_detections += 1

                            scores = identity["scores"]

                            timestamp = datetime.now().isoformat(
                                timespec="seconds"
                            )

                            row = {
                                "timestamp": timestamp,
                                "frame_number": frame_number,
                                "detected_species": class_name,
                                "detection_confidence": round(
                                    confidence, 4
                                ),
                                "predicted_id": identity["predicted_id"],
                                "best_score": round(
                                    identity["best_score"], 4
                                ),
                                "second_best_id": identity["second_best_id"],
                                "second_best_score": round(
                                    identity["second_best_score"], 4
                                ),
                                "margin": round(
                                    identity["margin"], 4
                                ),
                                "decision": identity["decision"],
                                "score_COW002": round(
                                    scores["COW002"], 4
                                ),
                                "score_COW369": round(
                                    scores["COW369"], 4
                                ),
                                "score_SHEEP001": round(
                                    scores["SHEEP001"], 4
                                ),
                            }

                            writer.writerow(row)
                            csv_file.flush()
                            saved_rows += 1

                            label = (
                                f'{class_name} | '
                                f'{identity["predicted_id"]} | '
                                f'{identity["best_score"]:.2f} | '
                                f'{identity["decision"]}'
                            )

                            color = (
                                (0, 200, 0)
                                if identity["decision"] == "CANDIDATE"
                                else (0, 165, 255)
                            )

                            cv2.rectangle(
                                frame,
                                (x1, y1),
                                (x2, y2),
                                color,
                                2
                            )

                            cv2.putText(
                                frame,
                                label,
                                (x1, max(25, y1 - 10)),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.55,
                                color,
                                2
                            )

                            print(
                                f'{class_name:10s} | '
                                f'{identity["predicted_id"]:8s} | '
                                f'Score: {identity["best_score"]:.3f} | '
                                f'Margin: {identity["margin"]:.3f} | '
                                f'{identity["decision"]}'
                            )

                cv2.putText(
                    frame,
                    "Q = Quit | Experimental identity test",
                    (15, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 255, 255),
                    2
                )

                cv2.imshow(
                    "LiveStock - Webcam Identity Experiment",
                    frame
                )

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    finally:

        camera.release()
        cv2.destroyAllWindows()

    print("\n======================================")
    print("EXPERIMENT COMPLETED")
    print("======================================")
    print("Frames read:", frame_number)
    print("Animal detections processed:", processed_detections)
    print("CSV rows saved:", saved_rows)
    print("Report:", csv_path)
    print("\nOriginal registrations and embeddings were not modified.")


if __name__ == "__main__":
    main()
