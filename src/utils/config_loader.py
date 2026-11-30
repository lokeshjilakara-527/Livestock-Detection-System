import pathlib
from typing import Any

import yaml

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "config"


class ConfigError(Exception):
    """Raised when a config file is missing or invalid."""


def load_yaml(name: str, config_dir: pathlib.Path = CONFIG_DIR) -> dict[str, Any]:
    path = config_dir / name
    if not path.is_file():
        raise ConfigError(f"Config file not found: {path}")
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML in {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"{path} must contain a mapping at the top level")
    return data


def resolve_path(relative: str) -> pathlib.Path:
    return PROJECT_ROOT / relative


def validate_classes(cfg: dict[str, Any]) -> list[str]:
    problems: list[str] = []
    livestock = cfg.get("livestock")
    wild = cfg.get("wild", [])
    active = cfg.get("active", [])

    if not isinstance(livestock, list) or not livestock:
        problems.append("'livestock' must be a non-empty list")
        livestock = []
    if not isinstance(wild, list):
        problems.append("'wild' must be a list")
        wild = []
    if not isinstance(active, list):
        problems.append("'active' must be a list")
        active = []

    overlap = set(livestock) & set(wild)
    if overlap:
        problems.append(f"Classes in both livestock and wild: {sorted(overlap)}")
    unknown_active = set(active) - (set(livestock) | set(wild))
    if unknown_active:
        problems.append(f"'active' contains undefined classes: {sorted(unknown_active)}")
    return problems


def validate_detection(cfg: dict[str, Any]) -> list[str]:
    problems: list[str] = []
    for key in ("weights_path", "image_size", "device",
                "confidence_threshold", "iou_threshold", "low_confidence_threshold"):
        if key not in cfg:
            problems.append(f"Missing key: {key}")
    if problems:
        return problems

    for key in ("confidence_threshold", "iou_threshold", "low_confidence_threshold"):
        value = cfg[key]
        if not isinstance(value, (int, float)) or not 0.0 <= value <= 1.0:
            problems.append(f"{key} must be a number between 0 and 1")
    if (not problems
            and cfg["low_confidence_threshold"] > cfg["confidence_threshold"]):
        problems.append("low_confidence_threshold must be <= confidence_threshold")
    if not isinstance(cfg["image_size"], int) or cfg["image_size"] <= 0:
        problems.append("image_size must be a positive integer")
    return problems
