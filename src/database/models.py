from datetime import datetime, timezone

import sqlalchemy
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class RegisteredAnimal(Base):
    __tablename__ = "registered_animals"

    id: Mapped[int] = mapped_column(sqlalchemy.Integer, primary_key=True)
    animal_id: Mapped[str] = mapped_column(sqlalchemy.String(50), unique=True, index=True)
    name: Mapped[str | None] = mapped_column(sqlalchemy.String(100))
    species: Mapped[str] = mapped_column(sqlalchemy.String(30))
    breed: Mapped[str | None] = mapped_column(sqlalchemy.String(60))
    gender: Mapped[str | None] = mapped_column(sqlalchemy.String(10))
    age_years: Mapped[float | None] = mapped_column(sqlalchemy.Float)
    date_of_birth: Mapped[datetime | None] = mapped_column(sqlalchemy.DateTime)
    farm_location: Mapped[str | None] = mapped_column(sqlalchemy.String(200))
    registered_at: Mapped[datetime] = mapped_column(sqlalchemy.DateTime, default=utcnow)
    reference_image_paths: Mapped[str | None] = mapped_column(sqlalchemy.Text)
    profile_status: Mapped[str] = mapped_column(sqlalchemy.String(20), default="active")

    detections: Mapped[list["DetectionRecord"]] = relationship(back_populates="animal")
    intrusion_events: Mapped[list["IntrusionEvent"]] = relationship(back_populates="animal")
    temperature_records: Mapped[list["TemperatureRecord"]] = relationship(back_populates="animal")


class DetectionRecord(Base):
    __tablename__ = "detection_records"

    id: Mapped[int] = mapped_column(sqlalchemy.Integer, primary_key=True)
    timestamp: Mapped[datetime] = mapped_column(sqlalchemy.DateTime, default=utcnow, index=True)
    camera_id: Mapped[str] = mapped_column(sqlalchemy.String(50), index=True)
    detected_class: Mapped[str] = mapped_column(sqlalchemy.String(30))
    confidence: Mapped[float] = mapped_column(sqlalchemy.Float)
    x1: Mapped[float] = mapped_column(sqlalchemy.Float)
    y1: Mapped[float] = mapped_column(sqlalchemy.Float)
    x2: Mapped[float] = mapped_column(sqlalchemy.Float)
    y2: Mapped[float] = mapped_column(sqlalchemy.Float)
    track_id: Mapped[int | None] = mapped_column(sqlalchemy.Integer)  # temporary, not a permanent identity
    animal_id: Mapped[int | None] = mapped_column(sqlalchemy.ForeignKey("registered_animals.id"))

    animal: Mapped["RegisteredAnimal | None"] = relationship(back_populates="detections")


class IntrusionEvent(Base):
    __tablename__ = "intrusion_events"

    id: Mapped[int] = mapped_column(sqlalchemy.Integer, primary_key=True)
    timestamp: Mapped[datetime] = mapped_column(sqlalchemy.DateTime, default=utcnow, index=True)
    camera_id: Mapped[str] = mapped_column(sqlalchemy.String(50))
    track_id: Mapped[int | None] = mapped_column(sqlalchemy.Integer)
    zone_id: Mapped[str] = mapped_column(sqlalchemy.String(50))
    species: Mapped[str] = mapped_column(sqlalchemy.String(30))
    breed: Mapped[str | None] = mapped_column(sqlalchemy.String(60))
    identity_status: Mapped[str] = mapped_column(sqlalchemy.String(20))
    event_type: Mapped[str] = mapped_column(sqlalchemy.String(40))
    confidence: Mapped[float | None] = mapped_column(sqlalchemy.Float)
    snapshot_path: Mapped[str | None] = mapped_column(sqlalchemy.String(300))
    alert_status: Mapped[str] = mapped_column(sqlalchemy.String(20), default="detected")
    animal_id: Mapped[int | None] = mapped_column(sqlalchemy.ForeignKey("registered_animals.id"))

    animal: Mapped["RegisteredAnimal | None"] = relationship(back_populates="intrusion_events")


class TemperatureRecord(Base):
    __tablename__ = "temperature_records"

    id: Mapped[int] = mapped_column(sqlalchemy.Integer, primary_key=True)
    timestamp: Mapped[datetime] = mapped_column(sqlalchemy.DateTime, default=utcnow, index=True)
    camera_id: Mapped[str | None] = mapped_column(sqlalchemy.String(50))
    measurement_region: Mapped[str | None] = mapped_column(sqlalchemy.String(50))
    temperature_value: Mapped[float] = mapped_column(sqlalchemy.Float)
    unit: Mapped[str] = mapped_column(sqlalchemy.String(5), default="C")
    measurement_method: Mapped[str] = mapped_column(sqlalchemy.String(60))
    data_source: Mapped[str] = mapped_column(sqlalchemy.String(100))
    is_simulated: Mapped[bool] = mapped_column(sqlalchemy.Boolean, default=False)
    ambient_temp_c: Mapped[float | None] = mapped_column(sqlalchemy.Float)
    humidity_pct: Mapped[float | None] = mapped_column(sqlalchemy.Float)
    threshold_status: Mapped[str] = mapped_column(sqlalchemy.String(30), default="not_evaluated")
    animal_id: Mapped[int | None] = mapped_column(sqlalchemy.ForeignKey("registered_animals.id"))

    animal: Mapped["RegisteredAnimal | None"] = relationship(back_populates="temperature_records")