"""Animal detector wrapper around Ultralytics YOLO.

Each detection carries a status: "ok" (>= confidence_threshold) or
"low_confidence" (between low_confidence_threshold and confidence_threshold).
"""
from dataclasses import dataclass
from typing import Optional

from src.utils.config_loader import (ConfigError, load_yaml, resolve_path,
                                     validate_detection)
from src.utils.logging_config import get_logger

logger = get_logger(__name__)

class ModelNotAvailableError(Exception):
    """Raised when the trained weights file does not exist."""


@dataclass
class Detection:
    x1: float
    y1: float
    x2: float
    y2: float
    class_name: str
    confidence: float
    status: str                      # "ok" or "low_confidence"
    track_id: Optional[int] = None   # temporary tracker ID, NOT a registered animal ID


class AnimalDetector:
    def __init__(self, weights_path: Optional[str] = None):
        cfg = load_yaml("detection.yaml")
        problems = validate_detection(cfg)
        if problems:
            raise ConfigError("detection.yaml invalid: " + "; ".join(problems))
        weights = resolve_path(weights_path or cfg["weights_path"])
        if not weights.is_file():
            raise ModelNotAvailableError(f"Trained weights not found: {weights}")

        from ultralytics import YOLO  # imported late so diagnostics stay fast

        self.model = YOLO(str(weights))
        self.names = self.model.names
        self.conf = float(cfg["confidence_threshold"])
        self.low = float(cfg["low_confidence_threshold"])
        self.iou = float(cfg["iou_threshold"])
        self.imgsz = int(cfg["image_size"])
        self.device = cfg["device"]
        logger.info("Detector loaded from %s (classes: %s)", weights, self.names)

    def _parse(self, result) -> list[Detection]:
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return []
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        classes = boxes.cls.cpu().numpy().astype(int)
        ids = (boxes.id.cpu().numpy().astype(int)
               if boxes.id is not None else [None] * len(confs))
        out = []
        for (x1, y1, x2, y2), c, k, tid in zip(xyxy, confs, classes, ids):
            status = "ok" if c >= self.conf else "low_confidence"
            out.append(Detection(float(x1), float(y1), float(x2), float(y2),
                                 self.names[int(k)], float(c), status,
                                 None if tid is None else int(tid)))
        return out

    def detect(self, frame) -> list[Detection]:
        res = self.model.predict(frame, conf=self.low, iou=self.iou,
                                 imgsz=self.imgsz, device=self.device, verbose=False)
        return self._parse(res[0])

    def track(self, frame) -> list[Detection]:
        res = self.model.track(frame, persist=True, conf=self.low, iou=self.iou,
                               imgsz=self.imgsz, device=self.device,
                               tracker="bytetrack.yaml", verbose=False)
        return self._parse(res[0])