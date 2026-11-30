"""Fine-tune a YOLO detector and evaluate it on the held-out test split.

Run:  python training/train_detector.py --data data/processed/cattle_image_1class/dataset.yaml
Quick smoke test:  add  --epochs 1
Outputs: outputs/runs/<name>/ (curves, weights), outputs/reports/<name>_test_metrics.json,
         models/detection/<name>.pt
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config_loader import load_yaml, validate_detection  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--name", default="animal_1class")
    ap.add_argument("--patience", type=int, default=15)
    args = ap.parse_args()

    cfg = load_yaml("detection.yaml")
    problems = validate_detection(cfg)
    if problems:
        print("detection.yaml problems:", problems)
        return 1
    data = Path(args.data)
    if not data.is_file():
        print("Dataset yaml not found:", data)
        return 1

    from ultralytics import YOLO  # imported late so --help is fast

    model = YOLO(cfg["base_model"])  # pretrained starting point (downloads once)
    model.train(
        data=str(data),
        epochs=args.epochs,
        imgsz=cfg["image_size"],
        batch=args.batch,
        device=cfg["device"],
        workers=0,
        patience=args.patience,
        seed=42,
        project=str(PROJECT_ROOT / "outputs" / "runs"),
        name=args.name,
        exist_ok=True,
    )

    best = PROJECT_ROOT / "outputs" / "runs" / args.name / "weights" / "best.pt"
    if not best.is_file():
        print("Training finished but best.pt was not found:", best)
        return 1

    # Final, honest measurement on the held-out TEST split
    tuned = YOLO(str(best))
    m = tuned.val(data=str(data), split="test", imgsz=cfg["image_size"],
                  device=cfg["device"], workers=0,
                  project=str(PROJECT_ROOT / "outputs" / "runs"),
                  name=f"{args.name}_test", exist_ok=True)
    metrics = {
        "dataset": str(data),
        "split": "test",
        "precision": float(m.box.mp),
        "recall": float(m.box.mr),
        "mAP50": float(m.box.map50),
        "mAP50_95": float(m.box.map),
        "inference_ms_per_image": float(m.speed["inference"]),
        "base_model": cfg["base_model"],
        "epochs_requested": args.epochs,
    }
    report = PROJECT_ROOT / "outputs" / "reports" / f"{args.name}_test_metrics.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    dest = PROJECT_ROOT / "models" / "detection" / f"{args.name}.pt"
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, dest)
    print("\n=== TEST RESULTS (measured, held-out test split) ===")
    for k, v in metrics.items():
        print(f"{k}: {v}")
    print("Weights copied to", dest)
    return 0


if __name__ == "__main__":
    sys.exit(main())