from ultralytics import YOLO

model = YOLO(
    "runs/yolo11/livestock_wildlife_retry/weights/best.pt"
)

metrics = model.val(
    data="data/combined_wildlife_v8/data.yaml",
    split="test",
    imgsz=640,
    batch=4,
    device=0,
    workers=0,
    plots=True,
    project="runs/yolo11",
    name="test_evaluation"
)

print("TEST RESULTS")
print("Precision:", metrics.box.mp)
print("Recall:", metrics.box.mr)
print("mAP50:", metrics.box.map50)
print("mAP50-95:", metrics.box.map)