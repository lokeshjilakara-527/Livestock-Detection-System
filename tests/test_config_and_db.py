from src.database.db import init_db, make_engine, session_scope
from src.database.models import RegisteredAnimal, TemperatureRecord
from src.utils.config_loader import validate_classes, validate_detection


def test_valid_classes():
    cfg = {"livestock": ["cattle", "goat"], "wild": [], "active": ["cattle"]}
    assert validate_classes(cfg) == []


def test_active_class_must_be_defined():
    cfg = {"livestock": ["cattle"], "wild": [], "active": ["zebra"]}
    assert any("undefined" in p for p in validate_classes(cfg))


def test_detection_threshold_bounds():
    cfg = {"weights_path": "x.pt", "image_size": 640, "device": "cpu",
           "confidence_threshold": 1.5, "iou_threshold": 0.5,
           "low_confidence_threshold": 0.2}
    assert validate_detection(cfg)


def test_database_roundtrip():
    engine = make_engine("sqlite:///:memory:")
    init_db(engine)
    with session_scope(engine) as s:
        animal = RegisteredAnimal(animal_id="COW001", name="Lakshmi",
                                  species="cattle", breed="Nellore")
        s.add(animal)
        s.flush()
        s.add(TemperatureRecord(temperature_value=38.5, measurement_method="test",
                                data_source="unit-test", is_simulated=True,
                                animal_id=animal.id))
    with session_scope(engine) as s:
        assert s.query(RegisteredAnimal).count() == 1
        assert s.query(TemperatureRecord).one().is_simulated is True