
from datetime import datetime, timezone


def create_temperature_record(
    animal_id,
    animal_name,
    temperature_c=None,
    source="unavailable",
):
    """Create a record for an animal's temperature measurement."""

    return {
        "animal_id": animal_id,
        "animal_name": animal_name,
        "temperature_c": temperature_c,
        "source": source,
        "measured_at": datetime.now(timezone.utc).isoformat(),
        "temperature_available": temperature_c is not None,
    }


if __name__ == "__main__":
    record = create_temperature_record(
        animal_id="animal_001",
        animal_name="Cow",
    )

    print("Example animal temperature record:")
    print(record)
