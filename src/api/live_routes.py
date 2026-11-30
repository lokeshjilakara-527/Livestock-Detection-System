
import base64
import logging
import re
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import torch
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from ultralytics import YOLO

from src.utils.config_loader import PROJECT_ROOT, load_yaml
from src.database.mongodb import get_database
from src.intrusion.email_alert import send_wildlife_alert
from src.identification.animal_registry import AnimalRegistry
from src.identification.embedding_extractor import EmbeddingExtractor, resolve_device
from src.identification.identity_matcher import IdentityMatcher

router = APIRouter(prefix="/live", tags=["Live Webcam"])
logger = logging.getLogger(__name__)

def resolve_model_path():
    """Prefer the configured trained model; fall back to project-root best.pt."""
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
ALERT_DIR = PROJECT_ROOT / "outputs" / "wildlife_alerts"
ALERT_DIR.mkdir(parents=True, exist_ok=True)

DOMESTIC_CLASSES = {
    "buffalo", "camel", "cow", "goat", "sheep"
}

WILDLIFE_CLASSES = {
    "elephant", "flamingo", "giraffe", "bear", "cheetah",
    "deer", "fox", "hyena", "lion", "spider", "tiger",
    "wild_boar", "wolf", "zebra"
}

CONFIDENCE_THRESHOLD = 0.35
CONFIRMATION_FRAMES = 3
ALERT_COOLDOWN_SECONDS = 300

_model = None
_model_lock = threading.Lock()
_state_lock = threading.Lock()
_identity_lock = threading.Lock()
_identity_registry = None
_identity_extractor = None
_identity_matcher = None
_identity_profiles_signature = None
_identity_last_refresh = 0.0
_last_detection_saved = {}

consecutive_hits = {}
last_alert_time = {}


class LiveFrame(BaseModel):
    image: str = Field(min_length=20, max_length=8_000_000)


def get_model():
    global _model

    if _model is None:
        with _model_lock:
            if _model is None:
                model_path = resolve_model_path()
                if not model_path.is_file():
                    raise RuntimeError(f"YOLO model not found: {model_path}. Place best.pt in the project root or set config/detection.yaml weights_path.")
                _model = YOLO(str(model_path))

    return _model


def get_identity_matcher():
    """Load registered profiles and the same embedding extractor used at registration."""
    global _identity_registry, _identity_extractor
    global _identity_matcher, _identity_profiles_signature, _identity_last_refresh

    with _identity_lock:
        if _identity_registry is None:
            _identity_registry = AnimalRegistry()

        if _identity_matcher is None or time.time() - _identity_last_refresh >= 15:
            profiles = _identity_registry.load_profiles()
            _identity_last_refresh = time.time()
        else:
            profiles = _identity_matcher.profiles
        signature = tuple(
            (p.animal_id, p.species, len(p.embeddings), tuple(p.embeddings.shape))
            for p in profiles
        )

        if _identity_extractor is None:
            cfg = load_yaml("detection.yaml")
            _identity_extractor = EmbeddingExtractor(
                device=resolve_device(cfg.get("device", "cpu"))
            )

        if _identity_matcher is None or signature != _identity_profiles_signature:
            _identity_matcher = IdentityMatcher(
                profiles=profiles,
                threshold=0.80,
                margin=0.05,
                review_threshold=0.45,
            )
            _identity_profiles_signature = signature

        return _identity_extractor, _identity_matcher, len(profiles)


def persist_detections(detections):
    """Persist throttled live detections in MongoDB.

    animal_id is stored as the stable string ID (for example GOAT001),
    not as the old SQLite integer foreign key.
    """
    now_epoch = time.time()
    pending = []

    for item in detections:
        track_id = item.get("track_id")
        key = (
            item.get("animal"),
            track_id if track_id is not None else tuple(item.get("box", [])),
        )

        if now_epoch - _last_detection_saved.get(key, 0) < 5:
            continue

        _last_detection_saved[key] = now_epoch
        pending.append(item)

    if not pending:
        return

    db = get_database()
    records = []
    timestamp = datetime.now(timezone.utc)

    for item in pending:
        box = item.get("box") or [0, 0, 0, 0]
        if len(box) != 4:
            box = [0, 0, 0, 0]

        animal_id = item.get("animal_id")
        if animal_id:
            registered = db["registered_animals"].find_one(
                {"animal_id": animal_id, "profile_status": "active"},
                {"_id": 1},
            )
            if registered is None:
                animal_id = None

        records.append({
            "timestamp": timestamp,
            "camera_id": "browser_webcam",
            "detected_class": str(item.get("animal", "unknown")).lower(),
            "confidence": float(item.get("confidence", 0)),
            "x1": float(box[0]),
            "y1": float(box[1]),
            "x2": float(box[2]),
            "y2": float(box[3]),
            "track_id": item.get("track_id"),
            "animal_id": animal_id,
        })

    if records:
        db["detection_records"].insert_many(records, ordered=False)


def persist_intrusion_event(name, confidence, frame):
    """Store a confirmed intrusion event in MongoDB and preserve its evidence."""
    image_path = ALERT_DIR / (
        f"{name}_{int(time.time())}_{uuid.uuid4().hex[:6]}.jpg"
    )
    snapshot_path = None

    try:
        if cv2.imwrite(str(image_path), frame):
            snapshot_path = str(image_path.relative_to(PROJECT_ROOT))
    except Exception:
        logger.exception("Could not save intrusion evidence image")

    event = {
        "timestamp": datetime.now(timezone.utc),
        "camera_id": "browser_webcam",
        "track_id": None,
        "zone_id": "default",
        "species": name,
        "identity_status": "unknown",
        "event_type": (
            "wildlife_intrusion"
            if name in WILDLIFE_CLASSES
            else "unrecognized_animal"
        ),
        "confidence": float(confidence),
        "snapshot_path": snapshot_path,
        "alert_status": "confirmed",
        "animal_id": None,
    }

    get_database()["intrusion_events"].insert_one(event)


def send_alert_in_background(animal_name, confidence, image):
    """Save an evidence image and send the existing email alert."""
    image_path = ALERT_DIR / (
        f"{animal_name}_{int(time.time())}_{uuid.uuid4().hex[:6]}.jpg"
    )

    try:
        if not cv2.imwrite(str(image_path), image):
            raise RuntimeError("Could not save wildlife evidence image.")

        # This matches the existing webcam alert sender's three arguments.
        send_wildlife_alert(
            animal_name,
            confidence,
            str(image_path),
        )

        logger.info("Wildlife alert requested for %s", animal_name)

    except Exception:
        logger.exception(
            "Failed to send wildlife alert for %s", animal_name
        )


@router.post("/frame")
def process_live_frame(payload: LiveFrame):
    """Detect animals in one webcam frame and trigger confirmed alerts."""
    try:
        encoded_string = payload.image

        # Accept a data URL or plain base64 image.
        if "," in encoded_string:
            encoded_string = encoded_string.split(",", 1)[1]

        image_bytes = base64.b64decode(
            encoded_string, validate=True
        )

        if len(image_bytes) > 5_000_000:
            raise HTTPException(
                status_code=413, detail="Image is too large."
            )

        buffer = np.frombuffer(image_bytes, dtype=np.uint8)
        frame = cv2.imdecode(buffer, cv2.IMREAD_COLOR)

        if frame is None:
            raise HTTPException(
                status_code=400, detail="Invalid webcam image."
            )

        model = get_model()

        with _model_lock:
            # persist=True retains temporary ByteTrack IDs between successive
            # webcam frames. These IDs are not registered animal identities.
            results = model.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                conf=CONFIDENCE_THRESHOLD,
                verbose=False,
                device=0 if torch.cuda.is_available() else "cpu",
            )

        detections = []
        wildlife_in_frame = {}
        identity_context = None

        if results and results[0].boxes is not None:
            result = results[0]

            for box in result.boxes:
                class_id = int(box.cls[0].item())
                confidence = float(box.conf[0].item())

                raw_name = str(result.names[class_id]).strip()
                normalized_name = raw_name.lower().replace(" ", "_")

                x1, y1, x2, y2 = map(
                    int, box.xyxy[0].tolist()
                )

                height, width = frame.shape[:2]
                x1 = max(0, min(x1, width - 1))
                y1 = max(0, min(y1, height - 1))
                x2 = max(0, min(x2, width))
                y2 = max(0, min(y2, height))

                category = (
                    "wild"
                    if normalized_name in WILDLIFE_CLASSES
                    else "domestic"
                    if normalized_name in DOMESTIC_CLASSES
                    else "unknown"
                )
                track_id = None
                if box.id is not None:
                    track_id = int(box.id[0].item())

                detection = {
                    "animal": raw_name,
                    "confidence": round(confidence, 3),
                    "type": category,
                    "box": [x1, y1, x2, y2],
                    "track_id": track_id,
                    "animal_id": None,
                    "animal_name": None,
                    "identity_status": "not_applicable",
                    "identity_similarity": None,
                    "identity_reason": "",
                }

                # Only domestic livestock are compared with registered profiles.
                if category == "domestic" and (x2 - x1) >= 16 and (y2 - y1) >= 16:
                    try:
                        if identity_context is None:
                            identity_context = get_identity_matcher()
                        extractor, matcher, profile_count = identity_context
                        if profile_count:
                            crop = frame[y1:y2, x1:x2]
                            embedding = extractor.embed_bgr(crop)
                            identity = matcher.match(
                                embedding,
                                species=normalized_name,
                            )
                            detection.update({
                                "animal_id": identity.animal_id,
                                "animal_name": identity.name,
                                "identity_status": identity.status,
                                "identity_similarity": round(float(identity.similarity), 4),
                                "identity_reason": identity.reason,
                            })
                        else:
                            detection["identity_status"] = "no_registered_profiles"
                    except Exception as identity_exc:
                        # Keep YOLO detections available if the identity model fails.
                        logger.exception("Identity matching failed for %s", raw_name)
                        detection["identity_status"] = "error"
                        detection["identity_reason"] = str(identity_exc)

                detections.append(detection)

                if (
                    category in {"wild", "unknown"}
                    and confidence >= CONFIDENCE_THRESHOLD
                ):
                    wildlife_in_frame[normalized_name] = max(
                        wildlife_in_frame.get(normalized_name, 0.0),
                        confidence,
                    )

        try:
            persist_detections(detections)
        except Exception:
            logger.exception("Could not persist live detection history")

        alerts_triggered = []

        with _state_lock:
            # Reset counts for wildlife absent from this frame.
            for name in list(consecutive_hits):
                if name not in wildlife_in_frame:
                    consecutive_hits[name] = 0

            for name, confidence in wildlife_in_frame.items():
                consecutive_hits[name] = (
                    consecutive_hits.get(name, 0) + 1
                )

                last_sent = last_alert_time.get(name, 0.0)
                confirmed = (
                    consecutive_hits[name] >= CONFIRMATION_FRAMES
                )
                cooldown_finished = (
                    time.time() - last_sent >= ALERT_COOLDOWN_SECONDS
                )

                if confirmed and cooldown_finished:
                    last_alert_time[name] = time.time()
                    consecutive_hits[name] = 0
                    alerts_triggered.append((name, confidence))

        # Record confirmed intrusion events and send email outside the state lock.
        for name, confidence in alerts_triggered:
            try:
                persist_intrusion_event(name, confidence, frame)
            except Exception:
                logger.exception("Could not persist intrusion event for %s", name)
            threading.Thread(
                target=send_alert_in_background,
                args=(name, confidence, frame.copy()),
                daemon=True,
            ).start()

        return {
            "success": True,
            "detection_count": len(detections),
            "detections": detections,
            "identity_matching": {
                "enabled": True,
                "registered_profiles": (
                    identity_context[2] if identity_context is not None else None
                ),
                "note": (
                    "Similarity is a feature score, not a probability. "
                    "Review uncertain matches; temporary track IDs are not animal IDs."
                ),
            },
            "alerts_triggered": [
                name for name, _ in alerts_triggered
            ],
            "message": (
                "Wildlife detected; alert triggered."
                if alerts_triggered
                else "Frame processed."
            ),
        }

    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Live webcam frame processing failed")
        raise HTTPException(
            status_code=500,
            detail=f"Live detection failed: {exc}",
        ) from exc
