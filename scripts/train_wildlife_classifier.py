
from pathlib import Path
import copy
import json
import random
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from torchvision.models import ResNet18_Weights
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt


# -------------------- Configuration --------------------
SEED = 42
DATA_DIR = Path("data/wildlife_classification")
MODEL_DIR = Path("models")
OUTPUT_DIR = Path("outputs/wildlife")

EPOCHS = 15
BATCH_SIZE = 32
LEARNING_RATE = 0.0003
PATIENCE = 5
IMAGE_SIZE = 224

MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

if device.type == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")


# -------------------- Image transformations --------------------
weights = ResNet18_Weights.DEFAULT

train_transform = transforms.Compose([
    transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.75, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(
        brightness=0.15, contrast=0.15, saturation=0.10
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])

eval_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


# -------------------- Load datasets --------------------
train_dir = DATA_DIR / "train"
val_dir = DATA_DIR / "val"
test_dir = DATA_DIR / "test"

for folder in [train_dir, val_dir, test_dir]:
    if not folder.is_dir():
        raise FileNotFoundError(f"Dataset folder not found: {folder}")

train_data = datasets.ImageFolder(train_dir, transform=train_transform)
val_data = datasets.ImageFolder(val_dir, transform=eval_transform)
test_data = datasets.ImageFolder(test_dir, transform=eval_transform)

classes = train_data.classes

if not classes:
    raise RuntimeError("No classes found in the training directory.")

for name, dataset in [
    ("validation", val_data),
    ("test", test_data),
]:
    if dataset.classes != classes:
        raise ValueError(f"Class folders in {name} do not match training.")

print(f"Number of classes: {len(classes)}")
print(f"Training images: {len(train_data)}")
print(f"Validation images: {len(val_data)}")
print(f"Test images: {len(test_data)}")
print("Classes:", ", ".join(classes))

train_loader = DataLoader(
    train_data, batch_size=BATCH_SIZE, shuffle=True,
    num_workers=0, pin_memory=(device.type == "cuda")
)
val_loader = DataLoader(
    val_data, batch_size=BATCH_SIZE, shuffle=False,
    num_workers=0, pin_memory=(device.type == "cuda")
)
test_loader = DataLoader(
    test_data, batch_size=BATCH_SIZE, shuffle=False,
    num_workers=0, pin_memory=(device.type == "cuda")
)


# -------------------- Build pretrained model --------------------
# Downloads pretrained weights on first use if they are not cached.
model = models.resnet18(weights=weights)

# Initially train the final classification layer.
for parameter in model.parameters():
    parameter.requires_grad = False

number_of_features = model.fc.in_features
model.fc = nn.Linear(number_of_features, len(classes))
model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(
    model.fc.parameters(), lr=LEARNING_RATE, weight_decay=0.01
)

best_val_accuracy = 0.0
best_state = copy.deepcopy(model.state_dict())
best_epoch = 0
epochs_without_improvement = 0

model_path = MODEL_DIR / "wildlife_resnet18_best.pth"
start_time = time.time()


# -------------------- Training and validation --------------------
for epoch in range(EPOCHS):
    model.train()
    train_loss_sum = 0.0
    train_correct = 0
    train_total = 0

    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad(set_to_none=True)
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        train_loss_sum += loss.item() * labels.size(0)
        train_correct += (outputs.argmax(1) == labels).sum().item()
        train_total += labels.size(0)

    train_loss = train_loss_sum / max(train_total, 1)
    train_accuracy = train_correct / max(train_total, 1)

    model.eval()
    val_loss_sum = 0.0
    val_correct = 0
    val_total = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            val_loss_sum += loss.item() * labels.size(0)
            val_correct += (outputs.argmax(1) == labels).sum().item()
            val_total += labels.size(0)

    val_loss = val_loss_sum / max(val_total, 1)
    val_accuracy = val_correct / max(val_total, 1)

    print(
        f"Epoch {epoch + 1:02}/{EPOCHS} | "
        f"train loss={train_loss:.4f} | "
        f"train acc={train_accuracy:.2%} | "
        f"val loss={val_loss:.4f} | "
        f"val acc={val_accuracy:.2%}"
    )

    if val_accuracy > best_val_accuracy:
        best_val_accuracy = val_accuracy
        best_epoch = epoch + 1
        best_state = copy.deepcopy(model.state_dict())
        epochs_without_improvement = 0

        torch.save({
            "model_state_dict": best_state,
            "classes": classes,
            "image_size": IMAGE_SIZE,
            "architecture": "resnet18",
            "best_epoch": best_epoch,
            "validation_accuracy": best_val_accuracy,
        }, model_path)

        print("  Saved new best model.")
    else:
        epochs_without_improvement += 1

    if epochs_without_improvement >= PATIENCE:
        print("Early stopping: validation accuracy did not improve.")
        break


# -------------------- Final test evaluation --------------------
model.load_state_dict(best_state)
model.eval()

all_labels = []
all_predictions = []

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)
        outputs = model(images)

        predictions = outputs.argmax(1).cpu().numpy()
        all_predictions.extend(predictions.tolist())
        all_labels.extend(labels.numpy().tolist())

test_accuracy = np.mean(
    np.array(all_predictions) == np.array(all_labels)
)

print("\n========== FINAL RESULTS ==========")
print(f"Best epoch: {best_epoch}")
print(f"Best validation accuracy: {best_val_accuracy:.2%}")
print(f"Test accuracy: {test_accuracy:.2%}")
print(f"Elapsed time: {(time.time() - start_time) / 60:.1f} minutes")
print(f"Saved model: {model_path.resolve()}")

report = classification_report(
    all_labels,
    all_predictions,
    labels=list(range(len(classes))),
    target_names=classes,
    output_dict=True,
    zero_division=0,
)

print("\nPer-class test results:")
print(classification_report(
    all_labels,
    all_predictions,
    labels=list(range(len(classes))),
    target_names=classes,
    zero_division=0,
))

with open(OUTPUT_DIR / "classification_report.json", "w") as file:
    json.dump(report, file, indent=2)

# Save confusion matrix.
cm = confusion_matrix(
    all_labels, all_predictions, labels=list(range(len(classes)))
)

fig, ax = plt.subplots(figsize=(16, 14))
image = ax.imshow(cm, interpolation="nearest")
ax.set_title("Wildlife Classifier - Test Confusion Matrix")
fig.colorbar(image, ax=ax)
ax.set_xlabel("Predicted species")
ax.set_ylabel("Actual species")
ax.set_xticks(range(len(classes)))
ax.set_yticks(range(len(classes)))
ax.set_xticklabels(classes, rotation=90, fontsize=8)
ax.set_yticklabels(classes, fontsize=8)
fig.tight_layout()

matrix_path = OUTPUT_DIR / "confusion_matrix.png"
fig.savefig(matrix_path, dpi=160)
plt.close(fig)

print(f"Classification report: {(OUTPUT_DIR / 'classification_report.json').resolve()}")
print(f"Confusion matrix: {matrix_path.resolve()}")
