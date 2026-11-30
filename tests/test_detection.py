import numpy as np
import pytest

from src.detection.detector import AnimalDetector, ModelNotAvailableError
from src.utils.config_loader import resolve_path

WEIGHTS = "models/detection/animal_1class.pt"


def test_missing_weights_raises():
    with pytest.raises(ModelNotAvailableError):
        AnimalDetector(weights_path="models/detection/does_not_exist.pt")


@pytest.mark.skipif(not resolve_path(WEIGHTS).is_file(),
                    reason="trained weights not available")
def test_blank_image_returns_list():
    det = AnimalDetector(weights_path=WEIGHTS)
    out = det.detect(np.zeros((640, 640, 3), dtype=np.uint8))
    assert isinstance(out, list)