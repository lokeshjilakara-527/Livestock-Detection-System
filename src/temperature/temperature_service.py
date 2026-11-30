
from datetime import datetime, timezone

from sqlalchemy import select

from src.database.db import make_engine, init_db, session_scope
from src.database.models import RegisteredAnimal, TemperatureRecord
from src.temperature.temperature_evaluator import (
    TemperatureThreshold,
    evaluate_temperature,
)


def save_temperature_record(
    temperature_c: float,
    data_source: str,
    measurement_method: str,
    animal_id: int | None = None,
    camera_id: str | None = None,
    measurement_region: str | None = None,
    ambient_temp_c: float | None = None,
    humidity_pct: float | None = None,
    is_simulated: bool = False,
    threshold_status: str = "not_evaluated",
    thresholds: TemperatureThreshold | None = None,
) -> int:
    """Save a temperature reading and optionally evaluate its status."""

    if not -50 <= temperature_c <= 150:
        raise ValueError("Temperature is outside the supported input range.")

    if not data_source.strip():
        raise ValueError("data_source must not be empty.")

    if not measurement_method.strip():
        raise ValueError("measurement_method must not be empty.")

    # Prevent common synthetic test labels from being marked as real.
    synthetic_markers = (
        "simulated",
        "synthetic",
        "software_test",
        "test_only",
    )

    source_and_method = f"{data_source} {measurement_method}".lower()

    if not is_simulated and any(
        marker in source_and_method
        for marker in synthetic_markers
    ):
        raise ValueError(
            "Synthetic test data cannot be saved as a real measurement. "
            "Set is_simulated=True."
        )

    if is_simulated:
        threshold_status = "simulated"
    elif thresholds is not None:
        evaluation = evaluate_temperature(
            temperature_c=temperature_c,
            thresholds=thresholds,
            is_simulated=False,
        )
        threshold_status = evaluation["status"]

    engine = make_engine()
    try:
        init_db(engine)

        with session_scope(engine) as session:
            if animal_id is not None:
                animal = session.get(RegisteredAnimal, animal_id)
                if animal is None:
                    raise ValueError(
                        f"No registered animal found with database ID {animal_id}."
                    )

            record = TemperatureRecord(
                timestamp=datetime.now(timezone.utc),
                camera_id=camera_id,
                measurement_region=measurement_region,
                temperature_value=temperature_c,
                unit="C",
                measurement_method=measurement_method,
                data_source=data_source,
                is_simulated=is_simulated,
                ambient_temp_c=ambient_temp_c,
                humidity_pct=humidity_pct,
                threshold_status=threshold_status,
                animal_id=animal_id,
            )

            session.add(record)
            session.flush()
            record_id = record.id

        return record_id
    finally:
        engine.dispose()


def get_temperature_history(
    animal_id: int | None = None,
    limit: int = 20,
) -> list[dict]:
    """Return recent temperature records, newest first."""

    if limit < 1:
        raise ValueError("limit must be at least 1.")

    engine = make_engine()
    try:
        init_db(engine)

        with session_scope(engine) as session:
            query = select(TemperatureRecord).order_by(
                TemperatureRecord.timestamp.desc()
            )

            if animal_id is not None:
                query = query.where(
                    TemperatureRecord.animal_id == animal_id
                )

            records = session.scalars(query.limit(limit)).all()

            return [
                {
                    "id": item.id,
                    "animal_id": item.animal_id,
                    "temperature_c": item.temperature_value,
                    "timestamp": item.timestamp.isoformat(),
                    "data_source": item.data_source,
                    "measurement_method": item.measurement_method,
                    "measurement_region": item.measurement_region,
                    "is_simulated": item.is_simulated,
                    "threshold_status": item.threshold_status,
                }
                for item in records
            ]
    finally:
        engine.dispose()


if __name__ == "__main__":
    print("Temperature service imported and ready.")
    print("No readings were inserted.")
