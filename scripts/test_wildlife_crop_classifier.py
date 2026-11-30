
from pathlib import Path
import cv2
import torch
from PIL import Image
from torchvision import models, transforms
from PytorchWildlife.models import detection as pw_detection

ROOT = Path(__file__).resolve().parents[1]
DATASET = Path(r"C:\Users\lokes\Downloads\Wildlife\animals\animals")
CHECKPOINT = ROOT / "models" / "wildlife_resnet18_best.pth"
OUTPUT = ROOT / "outputs" / "wildlife" / "crop_tests"
OUTPUT.mkdir(parents=True, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Load your trained 23-species classifier
checkpoint = torch.load(
    CHECKPOINT, map_location=DEVICE, weights_only=False
)

print("Checkpoint type:", type(checkpoint).__name__)

if isinstance(checkpoint, dict):
    print("Checkpoint keys:", list(checkpoint.keys()))

# Try common checkpoint formats
if isinstance(checkpoint, dict):
    class_names = checkpoint.get("class_names", checkpoint.get("classes"))
    state_dict = checkpoint.get(
        "model_state_dict",
        checkpoint.get("state_dict", checkpoint.get("model"))
    )
else:
    class_names = None
    state_dict = None

if class_names is None or state_dict is None:
    raise ValueError(
        "Unexpected checkpoint format. Send me the checkpoint keys printed above."
    )

if isinstance(class_names, dict):
    class_names = [
        name for name, index in
        sorted(class_names.items(), key=lambda item: item[1])
    ]

model = models.resnet18(weights=None)
model.fc = torch.nn.Linear(model.fc.in_features, len(class_names))
model.load_state_dict(state_dict)
model.to(DEVICE).eval()

preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# Load MegaDetector
detector = pw_detection.MegaDetectorV6(
    version="MDV6-yolov10-c",
    device=DEVICE
)

for species in ["elephant", "tiger", "bear", "deer", "fox"]:
    folder = DATASET / species
    images = list(folder.glob("*.jpg")) + list(folder.glob("*.jpeg"))

    if not images:
        print(f"\nNo image found for {species}")
        continue

    image_path = images[0]
    image = cv2.imread(str(image_path))

    result = detector.single_image_detection(
        str(image_path), det_conf_thres=0.10
    )

    boxes = result["detections"].xyxy
    scores = result["detections"].confidence

    print(f"\nActual folder: {species} | Boxes: {len(boxes)}")

    for i, (box, score) in enumerate(zip(boxes, scores)):
        x1, y1, x2, y2 = map(int, box)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(image.shape[1], x2), min(image.shape[0], y2)

        if x2 <= x1 or y2 <= y1:
            continue

        crop = image[y1:y2, x1:x2]
        crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        tensor = preprocess(Image.fromarray(crop_rgb)).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            probabilities = torch.softmax(model(tensor), dim=1)[0]
            values, indices = torch.topk(probabilities, k=3)

        predictions = [
            f"{class_names[idx]} ({val:.1%})"
            for val, idx in zip(values.cpu().tolist(), indices.cpu().tolist())
        ]

        print(
            f"  Box {i + 1}, detector={score:.1%}: "
            + ", ".join(predictions)
        )

        cv2.imwrite(
            str(OUTPUT / f"{species}_{i + 1}.jpg"), crop
        )

print(f"\nCrops saved to: {OUTPUT}")
