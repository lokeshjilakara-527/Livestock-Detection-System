
from pathlib import Path
import argparse

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms


MODEL_PATH = Path("models/wildlife_resnet18_best.pth")

parser = argparse.ArgumentParser()
parser.add_argument("image", help="Path to a wildlife image")
args = parser.parse_args()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

checkpoint = torch.load(
    MODEL_PATH,
    map_location=device,
    weights_only=True,
)

classes = checkpoint["classes"]
image_size = checkpoint["image_size"]

model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, len(classes))
model.load_state_dict(checkpoint["model_state_dict"])
model.to(device)
model.eval()

transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(image_size),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])

image_path = Path(args.image)

if not image_path.is_file():
    raise FileNotFoundError(f"Image not found: {image_path}")

with Image.open(image_path) as image:
    image = image.convert("RGB")
    tensor = transform(image).unsqueeze(0).to(device)

with torch.no_grad():
    probabilities = torch.softmax(model(tensor), dim=1)[0]
    top_values, top_indices = torch.topk(
        probabilities, k=min(3, len(classes))
    )

print("\nWildlife classification results")
for rank, (score, index) in enumerate(
    zip(top_values.tolist(), top_indices.tolist()), start=1
):
    print(f"{rank}. {classes[index]}: {score:.2%}")

print("\nNote: confidence is not a guarantee of correctness.")
