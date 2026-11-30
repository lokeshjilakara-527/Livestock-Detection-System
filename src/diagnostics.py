import importlib
import sys

from src.database.db import init_db, make_engine
from src.utils.config_loader import (ConfigError, load_yaml, resolve_path,
                                     validate_classes, validate_detection)

REQUIRED_PACKAGES = ["numpy", "pandas", "yaml", "cv2", "torch", "torchvision",
                     "ultralytics", "sqlalchemy", "fastapi", "streamlit", "sklearn"]


def check_packages() -> list[str]:
    missing = []
    for name in REQUIRED_PACKAGES:
        try:
            importlib.import_module(name)
        except ImportError:
            missing.append(name)
    return missing


def main() -> int:
    status: dict[str, str] = {}
    exit_code = 0

    print(f"Python {sys.version.split()[0]}")

    missing = check_packages()
    status["packages"] = "OK" if not missing else f"MISSING: {', '.join(missing)}"
    if missing:
        exit_code = 1

    try:
        import torch
        status["compute"] = ("GPU: " + torch.cuda.get_device_name(0)
                             if torch.cuda.is_available() else "CPU only")
    except ImportError:
        status["compute"] = "torch not installed"

    try:
        classes_cfg = load_yaml("classes.yaml")
        det_cfg = load_yaml("detection.yaml")
        problems = validate_classes(classes_cfg) + validate_detection(det_cfg)
        status["config"] = "OK" if not problems else "INVALID: " + "; ".join(problems)
        if problems:
            exit_code = 1

        weights = resolve_path(det_cfg["weights_path"])
        status["detector_weights"] = ("FOUND" if weights.is_file()
                                      else "NOT AVAILABLE (custom model not trained yet)")
        status["active_classes"] = (", ".join(classes_cfg.get("active", []))
                                    or "none (no trained model)")
    except ConfigError as exc:
        status["config"] = f"ERROR: {exc}"
        exit_code = 1

    try:
        engine = make_engine()
        init_db(engine)
        status["database"] = "OK"
    except Exception as exc:
        status["database"] = f"ERROR: {exc}"
        exit_code = 1

    print("\n=== SYSTEM STATUS ===")
    for key, value in status.items():
        print(f"{key:<18}: {value}")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())