"""MongoDB-backed history endpoints for livestock detections and alerts."""

from datetime import datetime, timezone

from bson import ObjectId
from fastapi import APIRouter, HTTPException, Query

from src.database.mongodb import get_database

router = APIRouter(prefix="/history", tags=["History"])


def _serialize_id(document):
    """Return a JSON-safe identifier for a MongoDB document."""
    value = document.get("_id")
    return str(value) if isinstance(value, ObjectId) else value


def _serialize_timestamp(value):
    """Return an ISO-8601 timestamp, preserving timezone information."""
    if isinstance(value, datetime):
        return value.isoformat()
    if value is None:
        return None
    return str(value)


def _animal_name(db, animal_id):
    """Resolve the registered animal name using its stable animal_id."""
    if not animal_id:
        return None
    animal = db["registered_animals"].find_one(
        {"animal_id": animal_id},
        {"name": 1},
    )
    return animal.get("name") if animal else None


@router.get("/alerts")
def get_alert_history(limit: int = Query(default=100, ge=1, le=500)):
    """Return intrusion events and real out-of-range temperature records."""
    try:
        db = get_database()

        intrusions = list(
            db["intrusion_events"]
            .find({})
            .sort("timestamp", -1)
            .limit(limit)
        )

        temperature_filter = {
            "is_simulated": False,
            "threshold_status": {
                "$in": [
                    "below_configured_range",
                    "above_configured_range",
                    "abnormal",
                ]
            },
        }
        temperatures = list(
            db["temperature_records"]
            .find(temperature_filter)
            .sort("timestamp", -1)
            .limit(limit)
        )

        alerts = []

        for item in intrusions:
            animal_id = item.get("animal_id")
            alerts.append({
                "id": _serialize_id(item),
                "category": "intrusion",
                "timestamp": _serialize_timestamp(item.get("timestamp")),
                "event_type": item.get("event_type"),
                "species": item.get("species"),
                "animal_id": animal_id,
                "confidence": item.get("confidence"),
                "alert_status": item.get("alert_status"),
                "snapshot_path": item.get("snapshot_path"),
            })

        for item in temperatures:
            animal_id = item.get("animal_id")
            alerts.append({
                "id": _serialize_id(item),
                "category": "temperature",
                "timestamp": _serialize_timestamp(item.get("timestamp")),
                "threshold_status": item.get("threshold_status"),
                "animal_id": animal_id,
                "temperature_c": item.get("temperature_value"),
                "alert_status": "requires_attention",
                "is_simulated": item.get("is_simulated", False),
            })

        # Newest first. Missing timestamps are placed at the end.
        alerts.sort(
            key=lambda row: row.get("timestamp") or "",
            reverse=True,
        )

        return {
            "count": min(len(alerts), limit),
            "alerts": alerts[:limit],
        }

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Could not load alert history: {exc}",
        ) from exc


@router.get("/animals/{animal_id}")
def get_animal_history(
    animal_id: str,
    limit: int = Query(default=100, ge=1, le=500),
):
    """Return detection and temperature history for one registered animal."""
    try:
        db = get_database()
        normalized_id = animal_id.strip().upper()

        animal = db["registered_animals"].find_one(
            {"animal_id": normalized_id, "profile_status": "active"}
        )

        if animal is None:
            raise HTTPException(
                status_code=404,
                detail="Registered animal not found",
            )

        # MongoDB history documents reference animals by stable string ID,
        # not by the former SQLite integer foreign key.
        detections = list(
            db["detection_records"]
            .find({"animal_id": normalized_id})
            .sort("timestamp", -1)
            .limit(limit)
        )

        temperatures = list(
            db["temperature_records"]
            .find({"animal_id": normalized_id})
            .sort("timestamp", -1)
            .limit(limit)
        )

        return {
            "animal": {
                "animal_id": animal.get("animal_id"),
                "name": animal.get("name"),
                "species": animal.get("species"),
                "breed": animal.get("breed"),
            },
            "detection_count": len(detections),
            "detections": [
                {
                    "id": _serialize_id(d),
                    "timestamp": _serialize_timestamp(d.get("timestamp")),
                    "species": d.get("detected_class"),
                    "confidence": d.get("confidence"),
                    "track_id": d.get("track_id"),
                    "box": [
                        d.get("x1", 0),
                        d.get("y1", 0),
                        d.get("x2", 0),
                        d.get("y2", 0),
                    ],
                }
                for d in detections
            ],
            "temperature_count": len(temperatures),
            "temperatures": [
                {
                    "id": _serialize_id(t),
                    "timestamp": _serialize_timestamp(t.get("timestamp")),
                    "temperature_c": t.get("temperature_value"),
                    "threshold_status": t.get("threshold_status"),
                    "is_simulated": t.get("is_simulated"),
                    "data_source": t.get("data_source"),
                }
                for t in temperatures
            ],
        }

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Could not load animal history: {exc}",
        ) from exc
