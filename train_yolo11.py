from pathlib import Path
from ultralytics import YOLO

def main():
    print("Loading YOLO11s model...")

    model = YOLO("yolo11s.pt")

    project_dir = Path(__file__).resolve().parent / "runs" / "yolo11"

    print("Starting YOLO11 livestock and wildlife training...")

    results = model.train(
        data="data/combined_wildlife_v8/data.yaml",

        epochs=100,
        imgsz=640,
        batch=4,

        device=0,
        workers=0,

        patience=20,
        pretrained=True,
        amp=True,

        cache=False,
        plots=True,
        save=True,

        project=str(project_dir),
        name="livestock_wildlife_retry",
        exist_ok=False
    )

    print("Training completed!")
    print("Best model location:")
    print(project_dir / "livestock_wildlife_retry" / "weights" / "best.pt")


if __name__ == "__main__":
    main()
