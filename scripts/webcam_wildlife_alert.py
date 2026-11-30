
from pathlib import Path
import time

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

from src.intrusion.email_alert import EmailAlertService


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "wildlife_resnet18_best.pth"

# Alert settings
CONFIDENCE_THRESHOLD = 0.85
CONSECUTIVE_FRAMES = 5
ALERT_COOLDOWN_SECONDS = 300


def load_wildlife_model():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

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

    return model, classes, transform, device


def main():
    model, classes, transform, device = load_wildlife_model()
    email_service = EmailAlertService()

    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        raise RuntimeError(
            "Could not open webcam. Check camera permissions or try camera index 1."
        )

    print("Wildlife webcam monitoring started.")
    print("Press Q in the webcam window to stop.")
    print(f"Running on: {device}")
    print(f"Confidence threshold: {CONFIDENCE_THRESHOLD:.0%}")

    last_prediction = None
    consecutive_count = 0
    last_alert_time = {}
    last_inference_time = 0.0

    try:
        while True:
            success, frame = camera.read()

            if not success:
                print("Could not read a webcam frame.")
                break

            # Run classification approximately twice per second.
            now = time.time()

            if now - last_inference_time >= 0.5:
                last_inference_time = now

                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pil_image = Image.fromarray(rgb_frame)
                tensor = transform(pil_image).unsqueeze(0).to(device)

                with torch.no_grad():
                    probabilities = torch.softmax(
                        model(tensor), dim=1
                    )[0]

                    confidence, index = torch.max(probabilities, dim=0)

                confidence = float(confidence.item())
                predicted_animal = classes[int(index.item())]
                print(
                    f"Prediction: {predicted_animal} | "
                    f"Confidence: {confidence:.2%}"
                )
                if confidence >= CONFIDENCE_THRESHOLD:
                    if predicted_animal == last_prediction:
                        consecutive_count += 1
                    else:
                        last_prediction = predicted_animal
                        consecutive_count = 1
                else:
                    last_prediction = None
                    consecutive_count = 0

                if (
                    last_prediction is not None
                    and consecutive_count >= CONSECUTIVE_FRAMES
                ):
                    previous_alert = last_alert_time.get(
                        predicted_animal, 0
                    )

                    if now - previous_alert >= ALERT_COOLDOWN_SECONDS:
                        subject = (
                            f"Wildlife Alert: {predicted_animal.title()} detected"
                        )

                        message = (
                            "A possible wild animal was classified by the "
                            "LiveStock webcam monitoring prototype.\n\n"
                            f"Predicted species: {predicted_animal}\n"
                            f"Model confidence: {confidence:.2%}\n"
                            f"Detection time: {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n"
                            "Note: This is an image-classification prediction, "
                            "not a confirmed animal detection. Please verify "
                            "the webcam footage."
                        )

                        print(
                            f"Possible wildlife: {predicted_animal} "
                            f"({confidence:.1%})"
                        )

                        if email_service.send_alert(subject, message):
                            last_alert_time[predicted_animal] = now

                        consecutive_count = 0

                if confidence >= CONFIDENCE_THRESHOLD:
                    display_text = (
                        f"{predicted_animal.title()}: {confidence:.1%}"
                    )
                else:
                    display_text = f"Uncertain: {confidence:.1%}"

                color = (
                    (0, 200, 0)
                    if confidence >= CONFIDENCE_THRESHOLD
                    else (0, 165, 255)
                )

                cv2.putText(
                    frame,
                    display_text,
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    color,
                    2,
                )

            cv2.imshow("Wildlife Webcam Monitor", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        camera.release()
        cv2.destroyAllWindows()
        print("Wildlife webcam monitoring stopped.")


if __name__ == "__main__":
    main()
