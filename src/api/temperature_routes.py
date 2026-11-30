
from typing import Optional

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from src.temperature.temperature_service import (
    get_temperature_history,
    save_temperature_record,
)
from src.temperature.temperature_evaluator import (
    TemperatureThreshold,
    evaluate_temperature,
)

router = APIRouter(prefix="/temperature", tags=["Temperature"])


class TemperatureReading(BaseModel):
    temperature_c: float = Field(ge=-50, le=150)
    data_source: str = Field(min_length=1, max_length=100)
    measurement_method: str = Field(min_length=1, max_length=100)
    animal_id: Optional[int] = Field(default=None, gt=0)
    camera_id: Optional[str] = None
    measurement_region: Optional[str] = None
    ambient_temp_c: Optional[float] = None
    humidity_pct: Optional[float] = Field(default=None, ge=0, le=100)
    is_simulated: bool = True
    minimum_c: Optional[float] = None
    maximum_c: Optional[float] = None


class TemperatureEvaluation(BaseModel):
    temperature_c: float = Field(ge=-50, le=150)
    minimum_c: float
    maximum_c: float
    is_simulated: bool = False


@router.post("/readings", status_code=201)
def create_reading(reading: TemperatureReading):
    try:
        if (reading.minimum_c is None) != (reading.maximum_c is None):
            raise ValueError("Provide both minimum_c and maximum_c, or neither.")
        thresholds = (TemperatureThreshold(minimum_c=reading.minimum_c, maximum_c=reading.maximum_c)
                      if reading.minimum_c is not None else None)
        record_id = save_temperature_record(
            temperature_c=reading.temperature_c,
            data_source=reading.data_source,
            measurement_method=reading.measurement_method,
            animal_id=reading.animal_id,
            camera_id=reading.camera_id,
            measurement_region=reading.measurement_region,
            ambient_temp_c=reading.ambient_temp_c,
            humidity_pct=reading.humidity_pct,
            is_simulated=reading.is_simulated,
            thresholds=thresholds,
        )
        return {
            "message": "Temperature reading saved",
            "record_id": record_id,
            "is_simulated": reading.is_simulated,
        }
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/history")
def read_history(
    animal_id: Optional[int] = Query(default=None, gt=0),
    limit: int = Query(default=20, ge=1, le=200),
):
    try:
        return {
            "count": len(
                get_temperature_history(animal_id=animal_id, limit=limit)
            ),
            "records": get_temperature_history(
                animal_id=animal_id, limit=limit
            ),
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/evaluate")
def evaluate_reading(reading: TemperatureEvaluation):
    thresholds = TemperatureThreshold(
        minimum_c=reading.minimum_c,
        maximum_c=reading.maximum_c,
    )
    return evaluate_temperature(
        temperature_c=reading.temperature_c,
        thresholds=thresholds,
        is_simulated=reading.is_simulated,
    )
