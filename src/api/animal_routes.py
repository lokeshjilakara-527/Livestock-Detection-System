
"""Animal registration, reference crop extraction and management."""

import base64
import logging
import re
import uuid
from pathlib import Path
import shutil


import cv2
import numpy as np
import torch
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field
from ultralytics import YOLO


from src.identification.animal_registry import AnimalRegistry
from src.identification.embedding_extractor import (
    EmbeddingExtractor,
    resolve_device,
)
from src.utils.config_loader import PROJECT_ROOT, load_yaml


router = APIRouter(prefix="/animals", tags=["Animals"])
logger = logging.getLogger(__name__)

def resolve_model_path():
    try:
        cfg = load_yaml("detection.yaml")
        configured = Path(str(cfg.get("weights_path", ""))).expanduser()
        if configured.is_file():
            return configured
        if not configured.is_absolute():
            candidate = PROJECT_ROOT / configured
            if candidate.is_file():
                return candidate
    except Exception:
        logger.exception("Could not read detection model configuration")
    fallback = PROJECT_ROOT / "best.pt"
    if fallback.is_file():
        return fallback
    return PROJECT_ROOT / "runs" / "yolo11" / "livestock_wildlife_retry" / "weights" / "best.pt"
STAGING_DIR = PROJECT_ROOT / "outputs" / "registration_staging"
STAGING_DIR.mkdir(parents=True, exist_ok=True)

registry = AnimalRegistry()

_model = None
_extractor = None

DOMESTIC_SPECIES = {
    "cow",
    "buffalo",
    "goat",
    "sheep",
    "camel",
}


# =========================================================
# REQUEST MODELS
# =========================================================

class RegisterAnimalRequest(BaseModel):
    session_id: str

    crop_ids: list[str] = Field(
        min_length=2,
        max_length=20,
    )

    animal_id: str = Field(
        min_length=2,
        max_length=50,
    )

    name: str = Field(
        min_length=1,
        max_length=100,
    )

    species: str = Field(
        min_length=1,
        max_length=30,
    )

    breed: str = Field(
        min_length=1,
        max_length=100,
    )

    # Set to True only after reviewing possible matching registered animals.
    confirm_possible_duplicate: bool = False


class UpdateAnimalRequest(BaseModel):
    name: str | None = Field(
        default=None,
        min_length=1,
        max_length=100,
    )

    breed: str | None = Field(
        default=None,
        min_length=1,
        max_length=100,
    )


# =========================================================
# MODEL AND EMBEDDING INITIALIZATION
# =========================================================

def get_model():
    global _model

    if _model is None:
        model_path = resolve_model_path()
        if not model_path.is_file():
            raise RuntimeError(f"YOLO model not found: {model_path}. Place best.pt in the project root or set config/detection.yaml weights_path.")

        _model = YOLO(str(model_path))

    return _model


def get_extractor():
    global _extractor

    if _extractor is None:
        cfg = load_yaml("detection.yaml")

        _extractor = EmbeddingExtractor(
            resolve_device(cfg["device"])
        )

    return _extractor


# =========================================================
# SESSION VALIDATION
# =========================================================

def safe_session(session_id: str) -> Path:

    if not re.fullmatch(r"[a-f0-9]{32}", session_id):
        raise HTTPException(
            status_code=400,
            detail="Invalid session ID.",
        )

    folder = (STAGING_DIR / session_id).resolve()

    if not folder.is_relative_to(STAGING_DIR.resolve()):
        raise HTTPException(
            status_code=400,
            detail="Invalid session path.",
        )

    if not folder.is_dir():
        raise HTTPException(
            status_code=404,
            detail="Upload session not found.",
        )

    return folder


def require_duplicate_review(
    images: list[Path],
    species: str,
    confirmed: bool,
) -> None:
    """Pause registration when existing profiles look potentially similar.

    Similarity is only a review signal, not proof that two images show the
    same physical animal. The caller may continue after explicit review.
    """
    if confirmed:
        return

    try:
        candidates = registry.find_similar_animals(
            images=images,
            extractor=get_extractor(),
            species=species,
        )
    except Exception as exc:
        logger.exception("Could not compare registration images")
        raise HTTPException(
            status_code=500,
            detail="Could not check for possible duplicate animals.",
        ) from exc

    if candidates:
        raise HTTPException(
            status_code=409,
            detail={
                "code": "possible_duplicate_review_required",
                "message": (
                    "These images may match an already registered animal. "
                    "Review the candidates. If this is a different animal, "
                    "confirm and submit the registration again."
                ),
                "candidates": candidates[:5],
                "requires_confirmation": True,
            },
        )


# =========================================================
# ANIMAL CROP EXTRACTION
# =========================================================

def extract_crop(frame, box):

    height, width = frame.shape[:2]

    x1, y1, x2, y2 = map(int, box)

    x1 = max(0, min(x1, width - 1))
    y1 = max(0, min(y1, height - 1))
    x2 = max(0, min(x2, width))
    y2 = max(0, min(y2, height))

    if x2 <= x1 or y2 <= y1:
        return None

    crop = frame[y1:y2, x1:x2]

    if crop.size == 0 or min(crop.shape[:2]) < 80:
        return None

    gray = cv2.cvtColor(
        crop,
        cv2.COLOR_BGR2GRAY,
    )

    blur_score = cv2.Laplacian(
        gray,
        cv2.CV_64F,
    ).var()

    if blur_score < 20:
        return None

    return crop


def save_crop(session_dir, crop, crop_number):

    crop_id = f"crop_{crop_number:03d}.jpg"
    crop_path = session_dir / crop_id

    if not cv2.imwrite(str(crop_path), crop):
        return None

    success, encoded = cv2.imencode(".jpg", crop)

    if not success:
        crop_path.unlink(missing_ok=True)
        return None

    return {
        "crop_id": crop_id,
        "image_data": (
            "data:image/jpeg;base64,"
            + base64.b64encode(
                encoded.tobytes()
            ).decode("ascii")
        ),
    }


# =========================================================
# VIDEO UPLOAD AND TRACKED CROP EXTRACTION
# =========================================================

@router.post("/video/crops")
async def create_animal_crops(video: UploadFile = File(...)):
    """Detect and track domestic animals in uploaded video."""

    allowed_extensions = {
        ".mp4",
        ".avi",
        ".mov",
        ".mkv",
        ".webm",
    }

    extension = Path(
        video.filename or ""
    ).suffix.lower()

    if extension not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail="Upload MP4, AVI, MOV, MKV, or WEBM video.",
        )

    session_id = uuid.uuid4().hex
    session_dir = STAGING_DIR / session_id
    session_dir.mkdir(parents=True, exist_ok=False)

    video_path = session_dir / f"upload{extension}"

    try:
        total_bytes = 0
        max_bytes = 500 * 1024 * 1024

        with video_path.open("wb") as output:

            while True:
                chunk = await video.read(1024 * 1024)

                if not chunk:
                    break

                total_bytes += len(chunk)

                if total_bytes > max_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail="Video exceeds the 500 MB limit.",
                    )

                output.write(chunk)

        if total_bytes == 0:
            raise HTTPException(
                status_code=400,
                detail="Uploaded video is empty.",
            )

        model = get_model()

        cap = cv2.VideoCapture(str(video_path))

        if not cap.isOpened():
            raise HTTPException(
                status_code=400,
                detail="Could not open uploaded video.",
            )

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        frame_step = max(1, int(fps / 2))

        frame_index = 0
        crops = []
        track_counts = {}

        device = (
            0 if torch.cuda.is_available()
            else "cpu"
        )

        try:
            while len(crops) < 40:

                success, frame = cap.read()

                if not success:
                    break

                current_frame = frame_index
                frame_index += 1

                # Track every frame to maintain continuity.
                results = model.track(
                    frame,
                    persist=True,
                    tracker="bytetrack.yaml",
                    conf=0.45,
                    verbose=False,
                    device=device,
                )

                if current_frame % frame_step != 0:
                    continue

                if not results or results[0].boxes is None:
                    continue

                result = results[0]
                boxes = result.boxes

                if boxes.id is None:
                    continue

                for index, box in enumerate(boxes):

                    class_id = int(box.cls[0].item())
                    confidence = float(box.conf[0].item())

                    species = (
                        str(result.names[class_id])
                        .strip()
                        .lower()
                    )

                    if species not in DOMESTIC_SPECIES:
                        continue

                    if confidence < 0.60:
                        continue

                    track_id = int(
                        boxes.id[index].item()
                    )

                    track_key = f"{species}_{track_id}"

                    if track_counts.get(track_key, 0) >= 8:
                        continue

                    crop = extract_crop(
                        frame,
                        box.xyxy[0].tolist(),
                    )

                    if crop is None:
                        continue

                    saved = save_crop(
                        session_dir,
                        crop,
                        len(crops) + 1,
                    )

                    if saved is None:
                        continue

                    saved.update({
                        "species": species,
                        "confidence": round(confidence, 3),
                        "track_id": track_id,
                        "frame": current_frame,
                        "time_seconds": round(
                            current_frame / fps, 2
                        ),
                    })

                    crops.append(saved)

                    track_counts[track_key] = (
                        track_counts.get(track_key, 0) + 1
                    )

                    if len(crops) >= 40:
                        break

        finally:
            cap.release()

        if not crops:
            raise HTTPException(
                status_code=422,
                detail=(
                    "No suitable tracked domestic animals found. "
                    "Try a clearer video with larger animals."
                ),
            )

        return {
            "success": True,
            "session_id": session_id,
            "crop_count": len(crops),
            "crops": crops,
            "message": (
                "Select at least two crops from the same tracked animal."
            ),
        }

    except HTTPException:
        raise

    except Exception as exc:
        logger.exception("Video crop extraction failed")

        raise HTTPException(
            status_code=500,
            detail=f"Video processing failed: {exc}",
        ) from exc

    finally:
        await video.close()
        video_path.unlink(missing_ok=True)


# =========================================================
# REGISTER ANIMAL
# =========================================================

@router.post("/register")
def register_animal(request: RegisterAnimalRequest):
    """Register an animal with its name and reference images."""

    animal_id = request.animal_id.strip().upper()
    name = request.name.strip()
    species = request.species.strip().lower()
    breed = request.breed.strip()

    if not re.fullmatch(r"[A-Z0-9_-]{2,50}", animal_id):
        raise HTTPException(
            status_code=400,
            detail="Invalid Animal ID.",
        )

    if not name:
        raise HTTPException(
            status_code=400,
            detail="Animal name is required.",
        )

    if species not in DOMESTIC_SPECIES:
        raise HTTPException(
            status_code=400,
            detail=(
                "Species must be one of: "
                + ", ".join(sorted(DOMESTIC_SPECIES))
            ),
        )

    if not breed:
        raise HTTPException(
            status_code=400,
            detail="Breed is required.",
        )

    if len(set(request.crop_ids)) != len(request.crop_ids):
        raise HTTPException(
            status_code=400,
            detail="Duplicate crop selections.",
        )

    session_dir = safe_session(request.session_id)
    selected_paths = []

    for crop_id in request.crop_ids:

        if not re.fullmatch(r"crop_\d{3}\.jpg", crop_id):
            raise HTTPException(
                status_code=400,
                detail="Invalid crop selection.",
            )

        crop_path = session_dir / crop_id

        if not crop_path.is_file():
            raise HTTPException(
                status_code=404,
                detail=f"Selected crop not found: {crop_id}",
            )

        selected_paths.append(crop_path)

    # Check selected video crops against existing profiles before registration.
    require_duplicate_review(
        images=selected_paths,
        species=species,
        confirmed=request.confirm_possible_duplicate,
    )

    try:
        row_id = registry.register(
            animal_id=animal_id,
            name=name,
            species=species,
            breed=breed,
            images=selected_paths,
            extractor=get_extractor(),
        )

        return {
            "success": True,
            "database_id": row_id,
            "animal_id": animal_id,
            "name": name,
            "species": species,
            "breed": breed,
            "selected_images": len(selected_paths),
            "message": (
                f"Animal {name} ({animal_id}) registered successfully."
            ),
        }

    except ValueError as exc:
        raise HTTPException(
            status_code=409,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        logger.exception("Animal registration failed")

        raise HTTPException(
            status_code=500,
            detail=f"Animal registration failed: {exc}",
        ) from exc


# =========================================================
# GET REGISTERED ANIMALS
# =========================================================

@router.get("/registered")
def get_registered_animals():
    """Return all active registered animal records from MongoDB."""

    try:
        animals = list(
            registry.animals.find(
                {"profile_status": "active"}
            ).sort("animal_id", 1)
        )

        animal_list = []
        for animal in animals:
            animal_id = animal.get("animal_id", "")
            registered_at = animal.get("registered_at")

            animal_list.append({
                "database_id": str(animal.get("_id", "")),
                "animal_id": animal_id,
                "name": animal.get("name"),
                "species": animal.get("species"),
                "breed": animal.get("breed"),
                "registered_at": (
                    registered_at.isoformat()
                    if hasattr(registered_at, "isoformat")
                    else registered_at
                ),
                "has_embeddings": (
                    PROJECT_ROOT
                    / "data"
                    / "registered"
                    / animal_id
                    / "embeddings.npy"
                ).is_file(),
            })

        return {
            "success": True,
            "count": len(animal_list),
            "animals": animal_list,
        }

    except Exception as exc:
        logger.exception("Could not load registered animals")
        raise HTTPException(
            status_code=500,
            detail="Could not load registered animals.",
        ) from exc


# =========================================================
# UPDATE REGISTERED ANIMAL
# =========================================================

@router.put("/registered/{animal_id}")
def update_registered_animal(
    animal_id: str,
    request: UpdateAnimalRequest,
):
    """Update an animal's name and/or breed."""

    if request.name is None and request.breed is None:
        raise HTTPException(
            status_code=400,
            detail="Provide a name or breed to update.",
        )

    try:
        result = registry.update_animal(
            animal_id=animal_id,
            name=request.name,
            breed=request.breed,
        )

        return {
            "success": True,
            "animal": result,
            "message": "Animal profile updated successfully.",
        }

    except ValueError as exc:
        status_code = (
            404 if "not found" in str(exc).lower()
            else 400
        )

        raise HTTPException(
            status_code=status_code,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        logger.exception("Animal update failed")

        raise HTTPException(
            status_code=500,
            detail="Could not update animal profile.",
        ) from exc


# =========================================================
# DELETE REGISTERED ANIMAL
# =========================================================

@router.delete("/registered/{animal_id}")
def delete_registered_animal(animal_id: str):
    """Permanently delete an animal profile and reference files."""

    try:
        result = registry.delete_animal(animal_id)

        return result

    except ValueError as exc:
        status_code = (
            404 if "not found" in str(exc).lower()
            else 400
        )

        raise HTTPException(
            status_code=status_code,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        logger.exception("Animal deletion failed")

        raise HTTPException(
            status_code=500,
            detail="Could not delete animal profile.",
        ) from exc


# =========================================================
# REGISTER ANIMAL USING MULTIPLE PHOTOS
# =========================================================

@router.post("/photos/register")
async def register_animal_with_photos(
    animal_id: str = Form(...),
    name: str = Form(...),
    species: str = Form(...),
    breed: str = Form(...),
    photos: list[UploadFile] = File(...),
    confirm_possible_duplicate: bool = Form(False),
):
    """Register one animal using multiple uploaded reference photos."""

    animal_id = animal_id.strip().upper()
    name = name.strip()
    species = species.strip().lower()
    breed = breed.strip()

    # Validate form fields
    if not re.fullmatch(r"[A-Z0-9_-]{2,50}", animal_id):
        raise HTTPException(
            status_code=400,
            detail="Animal ID must contain 2–50 letters, numbers, underscores or hyphens.",
        )

    if not name:
        raise HTTPException(
            status_code=400,
            detail="Animal name is required.",
        )

    if species not in DOMESTIC_SPECIES:
        raise HTTPException(
            status_code=400,
            detail="Unsupported species. Choose cow, buffalo, goat, sheep or camel.",
        )

    if not breed:
        raise HTTPException(
            status_code=400,
            detail="Breed is required.",
        )

    # Validate photo count
    if not 2 <= len(photos) <= 20:
        raise HTTPException(
            status_code=400,
            detail="Upload between 2 and 20 reference photos.",
        )

    allowed_extensions = {".jpg", ".jpeg", ".png", ".webp"}
    max_photo_size = 10 * 1024 * 1024

    # Create a temporary upload folder
    session_id = uuid.uuid4().hex
    session_dir = STAGING_DIR / f"photos_{session_id}"
    session_dir.mkdir(parents=True, exist_ok=False)

    saved_paths = []

    try:
        for index, photo in enumerate(photos, start=1):
            extension = Path(photo.filename or "").suffix.lower()

            if extension not in allowed_extensions:
                raise HTTPException(
                    status_code=400,
                    detail=f"Unsupported image format: {photo.filename}",
                )

            content = await photo.read()

            if not content:
                raise HTTPException(
                    status_code=400,
                    detail=f"Photo {index} is empty.",
                )

            if len(content) > max_photo_size:
                raise HTTPException(
                    status_code=413,
                    detail=f"Photo {index} exceeds the 10 MB limit.",
                )

            # Confirm that the uploaded file is a valid image
            image_array = np.frombuffer(content, dtype=np.uint8)
            image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

            if image is None:
                raise HTTPException(
                    status_code=400,
                    detail=f"Photo {index} is not a valid image.",
                )

            if min(image.shape[:2]) < 80:
                raise HTTPException(
                    status_code=400,
                    detail=f"Photo {index} is too small. Use clearer images.",
                )

            photo_path = session_dir / f"photo_{index:03d}{extension}"
            photo_path.write_bytes(content)

            saved_paths.append(photo_path)

        # Check uploaded photos against existing profiles before registration.
        require_duplicate_review(
            images=saved_paths,
            species=species,
            confirmed=confirm_possible_duplicate,
        )

        # Generate embeddings and save the animal profile
        row_id = registry.register(
            animal_id=animal_id,
            name=name,
            species=species,
            breed=breed,
            images=saved_paths,
            extractor=get_extractor(),
        )

        return {
            "success": True,
            "database_id": row_id,
            "animal_id": animal_id,
            "name": name,
            "species": species,
            "breed": breed,
            "selected_images": len(saved_paths),
            "message": f"Animal {name} ({animal_id}) registered successfully using photos.",
        }

    except HTTPException:
        raise

    except ValueError as exc:
        raise HTTPException(
            status_code=409,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        logger.exception("Photo-based animal registration failed")

        raise HTTPException(
            status_code=500,
            detail=f"Photo registration failed: {exc}",
        ) from exc

    finally:
        for photo in photos:
            await photo.close()

        shutil.rmtree(session_dir, ignore_errors=True)

# =========================================================
# WEBCAM FRAME DETECTION
# =========================================================

@router.post("/detect/frame")
async def detect_frame(frame: UploadFile = File(...)):
    """Run YOLO detection on one webcam frame."""

    try:
        if frame.content_type not in (
            "image/jpeg",
            "image/png",
        ):
            raise HTTPException(
                status_code=400,
                detail="Upload a JPEG or PNG frame.",
            )

        content = await frame.read()

        if not content or len(content) > 5 * 1024 * 1024:
            raise HTTPException(
                status_code=400,
                detail="Frame is empty or exceeds 5 MB.",
            )

        image_array = np.frombuffer(
            content,
            dtype=np.uint8,
        )

        image = cv2.imdecode(
            image_array,
            cv2.IMREAD_COLOR,
        )

        if image is None:
            raise HTTPException(
                status_code=400,
                detail="Could not decode the image.",
            )

        results = get_model().predict(
            image,
            conf=0.45,
            verbose=False,
            device=(
                0 if torch.cuda.is_available()
                else "cpu"
            ),
        )

        detections = []

        if results and results[0].boxes is not None:

            result = results[0]
            height, width = image.shape[:2]

            for box in result.boxes:

                x1, y1, x2, y2 = map(
                    int,
                    box.xyxy[0].tolist(),
                )

                class_id = int(box.cls[0].item())
                confidence = float(box.conf[0].item())

                detections.append({
                    "species": str(result.names[class_id]),
                    "confidence": round(confidence, 3),
                    "box": [
                        max(0, x1),
                        max(0, y1),
                        min(width, x2),
                        min(height, y2),
                    ],
                })

        return {
            "success": True,
            "count": len(detections),
            "detections": detections,
        }

    except HTTPException:
        raise

    except Exception as exc:
        logger.exception("Frame detection failed")

        raise HTTPException(
            status_code=500,
            detail=f"Frame detection failed: {exc}",
        ) from exc

    finally:
        await frame.close()
