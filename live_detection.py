from collections import deque
from pathlib import Path
from datetime import datetime
import threading
import time
import os
import subprocess

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from src.identification.animal_registry import AnimalRegistry
from src.identification.embedding_extractor import EmbeddingExtractor, resolve_device
from src.identification.identity_matcher import IdentityMatcher
from src.utils.config_loader import PROJECT_ROOT, load_yaml
from src.temperature.visual_heatmap import apply_visual_heatmap
from src.intrusion.email_alert import (
    send_wildlife_alert,
    send_unknown_animal_alert,
)

MODEL_PATH = (
    PROJECT_ROOT / "runs" / "yolo11" / "livestock_wildlife_retry"
    / "weights" / "best.pt"
)
# YOLOv11 base model (COCO-pretrained). Used only for generic person and
# animal boxes; species names come exclusively from best.pt.
GENERIC_DETECTOR_PATH = PROJECT_ROOT / "yolo11s.pt"
COCO_PERSON = 0
# COCO: bird, cat, dog, horse, sheep, cow, elephant, bear, zebra, giraffe
COCO_ANIMALS = [14, 15, 16, 17, 18, 19, 20, 21, 22, 23]
ALERTS_DIR = Path(__file__).resolve().parent / "alerts"

CAMERA_INDEX = 0
IMAGE_SIZE = 640
FRAME_CONFIDENCE = 0.60
IOU_THRESHOLD = 0.50
DEVICE = 0 if torch.cuda.is_available() else "cpu"
SHOW_DEBUG = True
GENERIC_ANIMAL_CONFIDENCE = 0.25
GENERIC_TRUSTED_CONFIDENCE = 0.50
PERSON_CONFIDENCE = 0.30        # low on purpose: better to over-detect humans
PERSON_MEMORY_FRAMES = 5        # keep recent person boxes to survive flicker
PERSON_GUARD_PAD = 0.08         # grow person boxes slightly for motion
HUMAN_IOU_SUPPRESS = 0.45       # candidate ~ same box as a person
HUMAN_SIZE_RATIO = (0.60, 1.60) # ...and about the same size as that person
HUMAN_CONTAIN_SUPPRESS = 0.80   # candidate lies inside a person box
HUMAN_CONTAIN_MIN_RATIO = 0.30  # ...and is not tiny (a held pet stays an animal)
NMS_IOU = 0.50
ALERT_CATEGORIES = {"WILDLIFE", "UNKNOWN"}

# Box colours (BGR): registered = green, not registered = yellow, wildlife = red.
COLOR_REGISTERED = (143, 209, 79)
COLOR_UNREGISTERED = (13, 194, 244)
COLOR_WILDLIFE = (58, 72, 229)
COLOR_HUMAN = (255, 180, 0)
CROP_CONFIDENCE = 0.50
BOX_PADDING = 0.10
MIN_BOX_SIZE = 32
MAX_ANIMALS_PER_FRAME = 15
CONFIRMATION_FRAMES = 3
ALERT_COOLDOWN_SECONDS = 300
LOG_REFRESH_INTERVAL = 60
IDENTITY_THRESHOLD = 0.80
IDENTITY_MARGIN = 0.05

WILDLIFE_CLASSES = {
    "Elephant", "Flamingo", "Giraffe", "Bear", "Cheetah", "Deer",
    "Fox", "Hyena", "Lion", "Spider", "Tiger", "Wild_Boar", "Wolf", "Zebra",
}
DOMESTIC_CLASSES = {"Buffalo", "Camel", "Cow", "Goat", "Sheep"}
DOMESTIC_NORMALIZED = {name.lower() for name in DOMESTIC_CLASSES} | {
    "cattle", "bull", "ox", "calf",
}
HUMAN_NAMES = {"human", "person", "people"}
consecutive_hits = {}
last_alert_time = {}


def clear_terminal():
    """Clear old terminal output without stopping the detection loop."""
    subprocess.run(
        ["cmd", "/c", "cls"] if os.name == "nt" else ["clear"],
        check=False,
    )
    refreshed_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print("========== LIVESTOCK DETECTION SYSTEM ==========")
    print(f"Terminal logs refreshed at {refreshed_at}.")
    print(f"Next refresh in {LOG_REFRESH_INTERVAL // 60} minutes.")
    print("Detection continues...\n")


def send_alert_in_background(category, animal_name, confidence, image_path):
    """Send the correct email template without blocking camera detection."""
    try:
        if category == "WILDLIFE":
            send_wildlife_alert(animal_name, confidence, image_path)
            print(
                f"\n[WILDLIFE EMAIL SENT] {animal_name} | "
                f"Confidence: {confidence:.1%} | Image: {image_path}"
            )
        elif category == "UNKNOWN":
            send_unknown_animal_alert(animal_name, confidence, image_path)
            print(
                f"\n[UNKNOWN ANIMAL EMAIL SENT] {animal_name} | "
                f"Confidence: {confidence:.1%} | Image: {image_path}"
            )
    except Exception as error:
        print(f"\n[{category} EMAIL FAILED] {animal_name}: {error}")


def add_panel_title(image, title):
    cv2.rectangle(image, (0, 0), (image.shape[1], 42), (30, 30, 30), -1)
    cv2.putText(
        image, title, (12, 28), cv2.FONT_HERSHEY_SIMPLEX,
        0.65, (255, 255, 255), 2, cv2.LINE_AA,
    )
    return image


def make_identity_label(identity, detected_name):
    """Registered animals are green; everything else is simply not registered."""
    if identity.status == "registered":
        display_name = identity.name or identity.animal_id
        return (
            f"{display_name} ({identity.animal_id}) {identity.similarity:.0%}",
            COLOR_REGISTERED,
        )
    return f"NOT REGISTERED: {detected_name}", COLOR_UNREGISTERED


def is_human_name(name):
    return str(name).strip().lower() in HUMAN_NAMES


def is_domestic_name(name):
    return str(name).strip().lower() in DOMESTIC_NORMALIZED


def box_area(box):
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def intersection_area(a, b):
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    return max(0.0, width) * max(0.0, height)


def box_iou(a, b):
    inter = intersection_area(a, b)
    union = box_area(a) + box_area(b) - inter
    return inter / union if union > 0 else 0.0


def expand_box(box, pad, width, height):
    pad_x = (box[2] - box[0]) * pad
    pad_y = (box[3] - box[1]) * pad
    return (
        max(0.0, box[0] - pad_x), max(0.0, box[1] - pad_y),
        min(float(width), box[2] + pad_x), min(float(height), box[3] + pad_y),
    )


def nms_boxes(detections, iou_threshold=NMS_IOU):
    """Merge duplicate boxes (highest confidence wins).

    A duplicate coming from the generic YOLO11 detector with high confidence
    marks the winner as ``trusted``.
    """
    kept = []
    for det in sorted(detections, key=lambda d: d["conf"], reverse=True):
        for winner in kept:
            if box_iou(det["box"], winner["box"]) >= iou_threshold:
                if (
                    det.get("source") == "generic"
                    and det["conf"] >= GENERIC_TRUSTED_CONFIDENCE
                ):
                    winner["trusted"] = True
                break
        else:
            kept.append(dict(det))
    return kept


def looks_like_human(box, person_boxes, trusted=False):
    area = box_area(box)
    if area <= 0:
        return False
    for person in person_boxes:
        person_area = box_area(person)
        inter = intersection_area(box, person)
        if person_area <= 0 or inter <= 0:
            continue
        ratio = area / person_area
        iou = inter / (area + person_area - inter)
        inside = inter / area
        if (
            iou >= HUMAN_IOU_SUPPRESS
            and HUMAN_SIZE_RATIO[0] <= ratio <= HUMAN_SIZE_RATIO[1]
        ):
            return True
        if (
            not trusted
            and inside >= HUMAN_CONTAIN_SUPPRESS
            and ratio >= HUMAN_CONTAIN_MIN_RATIO
        ):
            return True
    return False


def detect_frame_species(classifier, frame, conf_threshold):
    """best.pt on the full frame.

    Returns (species -> best confidence, list of box dicts).
    """
    result = classifier.predict(
        source=frame,
        imgsz=IMAGE_SIZE,
        conf=conf_threshold,
        iou=IOU_THRESHOLD,
        device=DEVICE,
        verbose=False,
    )[0]
    species = {}
    detections = []
    if result.boxes is not None:
        for box in result.boxes:
            name = str(classifier.names[int(box.cls[0].item())])
            conf = float(box.conf[0].item())
            species[name] = max(species.get(name, 0.0), conf)
            detections.append({
                "box": tuple(box.xyxy[0].tolist()),
                "conf": conf,
                "name": name,
                "source": "species",
            })
    return species, detections


def detect_generic(detector, frame):
    """YOLOv11 COCO detector: person boxes and generic animal boxes."""
    result = detector.predict(
        source=frame,
        imgsz=IMAGE_SIZE,
        conf=min(PERSON_CONFIDENCE, GENERIC_ANIMAL_CONFIDENCE),
        iou=IOU_THRESHOLD,
        device=DEVICE,
        classes=[COCO_PERSON] + COCO_ANIMALS,
        verbose=False,
    )[0]
    persons, animals = [], []
    if result.boxes is not None:
        for box in result.boxes:
            class_index = int(box.cls[0].item())
            conf = float(box.conf[0].item())
            det = {
                "box": tuple(box.xyxy[0].tolist()),
                "conf": conf,
                "name": str(detector.names[class_index]),
                "source": "generic",
            }
            if class_index == COCO_PERSON:
                if conf >= PERSON_CONFIDENCE:
                    persons.append(det)
            elif conf >= GENERIC_ANIMAL_CONFIDENCE:
                animals.append(det)
    return persons, animals


def draw_detection(images, box, label, color):
    x1, y1, x2, y2 = map(int, box)
    for image in images:
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            image, label, (x1, max(58, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA,
        )


def classify_crop(classifier, crop):
    """Classify one animal crop against every class known to best.pt."""
    result = classifier.predict(
        source=crop,
        imgsz=IMAGE_SIZE,
        conf=CROP_CONFIDENCE,
        iou=IOU_THRESHOLD,
        device=DEVICE,
        verbose=False,
    )[0]

    if result.boxes is None:
        return None

    candidates = []
    for box in result.boxes:
        class_index = int(box.cls[0].item())
        name = str(classifier.names[class_index])
        confidence = float(box.conf[0].item())
        candidates.append((confidence, name))

    if not candidates:
        return None
    confidence, name = max(candidates)
    return name, confidence


def register_detection(detections, category, name, confidence):
    """Keep the highest confidence for each category/name in this frame."""
    key = (category, name)
    detections[key] = max(detections.get(key, 0.0), confidence)


def main():
    if not MODEL_PATH.is_file():
        print(f"Model not found: {MODEL_PATH}")
        return

    ALERTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading species model (best.pt)...")
    classifier = YOLO(str(MODEL_PATH))
    print("Classes:", classifier.names)

    print("\nLoading YOLOv11 generic detector (people + animal boxes)...")
    generic_source = (
        str(GENERIC_DETECTOR_PATH)
        if GENERIC_DETECTOR_PATH.is_file()
        else GENERIC_DETECTOR_PATH.name
    )
    generic_detector = YOLO(generic_source)
    if str(generic_detector.names.get(COCO_PERSON)) != "person":
        print(
            "The generic detector must be a COCO-trained YOLO11 model "
            "(class 0 = person), e.g. yolo11s.pt."
        )
        return
    person_memory = deque(maxlen=PERSON_MEMORY_FRAMES)

    print("\nLoading registered animal profiles...")
    detection_cfg = load_yaml("detection.yaml")
    device = resolve_device(detection_cfg["device"])

    registry = AnimalRegistry()
    profiles = registry.load_profiles()

    if profiles:
        print(f"Loaded {len(profiles)} registered animal profiles:")
        for profile in profiles:
            print(f"  {profile.animal_id} | {profile.name} | {profile.species}")

        print("\nLoading identity feature extractor...")
        extractor = EmbeddingExtractor(device=device)
        matcher = IdentityMatcher(
            profiles=profiles,
            threshold=IDENTITY_THRESHOLD,
            margin=IDENTITY_MARGIN,
        )
        print("Identity matching is ready.")
    else:
        # Detection and alerts must still work when no animals are registered.
        extractor = None
        matcher = None
        print("No registered profiles. Domestic animals will be treated as unknown.")

    print("\nOpening webcam...")
    camera = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    if not camera.isOpened():
        camera.release()
        camera = cv2.VideoCapture(CAMERA_INDEX)

    if not camera.isOpened():
        camera.release()
        print("Could not open webcam. Check camera permissions.")
        return

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    window_name = "LiveStock AI | Detection + Visual Heatmap"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 1280, 560)

    print("\nLive detection started.")
    print("Wildlife -> WILDLIFE email alert")
    print("Unregistered domestic cattle -> displayed only; no email alert")
    print("Unknown domestic animals -> displayed only; no email alert")
    print("Other unknown animal classes -> UNKNOWN ANIMAL email alert")
    print("Human -> displayed only; no email alert")
    print(f"Alerts require {CONFIRMATION_FRAMES} consecutive frames.")
    print(f"Alert cooldown: {ALERT_COOLDOWN_SECONDS} seconds.")
    print("Press Q or ESC to quit.\n")

    last_log_refresh = time.monotonic()

    try:
        while True:
            if time.monotonic() - last_log_refresh >= LOG_REFRESH_INTERVAL:
                clear_terminal()
                last_log_refresh = time.monotonic()

            success, frame = camera.read()
            if not success or frame is None:
                print("\nUnable to read webcam frame.")
                break

            normal_frame = frame.copy()
            heatmap_frame = apply_visual_heatmap(frame)
            frame_alerts = {}

            try:
                height, width = frame.shape[:2]

                # Stage 1: YOLOv11 detections on the full frame.
                frame_species, species_boxes = detect_frame_species(
                    classifier, frame, FRAME_CONFIDENCE
                )
                generic_persons, generic_animals = detect_generic(
                    generic_detector, frame
                )

                # Stage 2: humans first. People come from the COCO YOLO11
                # detector (and best.pt, if it has a human class). They are
                # drawn, never alerted, and used to veto animal candidates.
                human_dets = nms_boxes(
                    generic_persons
                    + [d for d in species_boxes if is_human_name(d["name"])]
                )
                person_memory.append([d["box"] for d in human_dets])
                guard_boxes = [
                    expand_box(b, PERSON_GUARD_PAD, width, height)
                    for boxes_in_frame in person_memory
                    for b in boxes_in_frame
                ]
                for det in human_dets:
                    draw_detection(
                        (normal_frame, heatmap_frame), det["box"],
                        f"Human {det['conf']:.0%}", COLOR_HUMAN,
                    )

                # Stage 3: animal candidates from both YOLO11 models, merged,
                # then every candidate that is really a person is removed.
                candidates = [
                    {
                        "box": d["box"], "conf": d["conf"],
                        "source": "generic", "hint": d["name"],
                        "trusted": d["conf"] >= GENERIC_TRUSTED_CONFIDENCE,
                    }
                    for d in generic_animals
                ] + [
                    {
                        "box": d["box"], "conf": d["conf"],
                        "source": "species", "hint": None, "trusted": False,
                    }
                    for d in species_boxes
                    if not is_human_name(d["name"])
                ]
                proposals = [
                    c for c in nms_boxes(candidates)
                    if not looks_like_human(
                        c["box"], guard_boxes, c.get("trusted", False)
                    )
                ][:MAX_ANIMALS_PER_FRAME]

                for proposal in proposals:
                    x1, y1, x2, y2 = map(int, proposal["box"])
                    pad_x = int((x2 - x1) * BOX_PADDING)
                    pad_y = int((y2 - y1) * BOX_PADDING)
                    x1 = max(0, min(x1, width - 1))
                    x2 = max(0, min(x2, width))
                    y1 = max(0, min(y1, height - 1))
                    y2 = max(0, min(y2, height))

                    if (x2 - x1) < MIN_BOX_SIZE or (y2 - y1) < MIN_BOX_SIZE:
                        continue

                    crop = frame[
                        max(0, y1 - pad_y):min(height, y2 + pad_y),
                        max(0, x1 - pad_x):min(width, x2 + pad_x),
                    ]
                    if crop.size == 0:
                        continue

                    picked = classify_crop(classifier, crop)
                    locator_confidence = proposal["conf"]

                    if picked is None:
                        # An animal (not a human) was found, but best.pt could
                        # not name it.
                        hint = proposal.get("hint")
                        unknown_domestic = is_domestic_name(hint)
                        name = "Unrecognized animal"
                        if hint:
                            name = f"Unrecognized animal ({hint})"
                        confidence = locator_confidence
                        category = "UNKNOWN"
                        label_kind = (
                            "UNKNOWN DOMESTIC" if unknown_domestic
                            else "UNKNOWN ANIMAL"
                        )
                        label = f"{label_kind} {confidence:.0%}"
                        box_color = COLOR_UNREGISTERED
                        if not unknown_domestic:
                            register_detection(
                                frame_alerts, category, name, confidence
                            )
                    else:
                        name, confidence = picked
                        normalized_name = name.strip().lower()

                        # Human is explicitly excluded from all animal alerts.
                        if normalized_name in HUMAN_NAMES:
                            category = "HUMAN"
                            label = f"Human {confidence:.0%}"
                            box_color = COLOR_HUMAN

                        elif name in WILDLIFE_CLASSES:
                            category = "WILDLIFE"
                            label = f"WILDLIFE: {name} {confidence:.0%}"
                            box_color = COLOR_WILDLIFE
                            register_detection(
                                frame_alerts, category, name, confidence
                            )

                        elif is_domestic_name(name):
                            if matcher is None or extractor is None:
                                category = "UNKNOWN"
                                label = f"NOT REGISTERED: {name}"
                                box_color = COLOR_UNREGISTERED
                                # Unregistered domestic cattle remain visible,
                                # but are not added to frame_alerts.
                            else:
                                try:
                                    embedding = extractor.embed_bgr(crop)
                                    identity = matcher.match(
                                        embedding,
                                        species=normalized_name,
                                    )
                                    label, box_color = make_identity_label(
                                        identity, name
                                    )

                                    if identity.status == "registered":
                                        category = "DOMESTIC"
                                    else:
                                        # Unregistered domestic cattle remain
                                        # visible, but do not trigger alerts.
                                        category = "UNKNOWN"

                                    if identity.reason:
                                        print(
                                            f"\n[IDENTITY] {name} -> {label} "
                                            f"| {identity.reason}"
                                        )
                                except Exception as error:
                                    print(f"\nIdentity matching error: {error}")
                                    category = "UNKNOWN"
                                    label = f"NOT REGISTERED: {name}"
                                    box_color = COLOR_UNREGISTERED
                                    # Identity errors are displayed as
                                    # unregistered, without triggering alerts.

                        else:
                            # Any recognized class outside the known wildlife,
                            # domestic, and human sets is an unknown animal.
                            category = "UNKNOWN"
                            label = f"UNKNOWN ANIMAL: {name} {confidence:.0%}"
                            box_color = COLOR_UNREGISTERED
                            register_detection(
                                frame_alerts, category, name, confidence
                            )

                    print(
                        f"\r{name}: {confidence:.0%} | {category} | {label}       ",
                        end="",
                        flush=True,
                    )

                    for image in (normal_frame, heatmap_frame):
                        cv2.rectangle(
                            image, (x1, y1), (x2, y2), box_color, 2
                        )
                        text_y = max(58, y1 - 8)
                        cv2.putText(
                            image, label, (x1, text_y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                            box_color, 2, cv2.LINE_AA,
                        )

                if SHOW_DEBUG:
                    seen = ", ".join(
                        f"{n} {c:.0%}" for n, c in frame_species.items()
                    ) or "no known best.pt class"
                    debug_text = (
                        f"best.pt: {seen} | animals: {len(proposals)} "
                        f"| humans: {len(human_dets)}"
                    )
                    for image in (normal_frame, heatmap_frame):
                        cv2.putText(
                            image, debug_text, (10, 466),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            (255, 255, 255), 1, cv2.LINE_AA,
                        )

                # Reset absent detections; maintain separate category counters.
                for key in list(consecutive_hits):
                    if key not in frame_alerts:
                        consecutive_hits[key] = 0

                # Send each alert only after consecutive confirmation and cooldown.
                for key, confidence in frame_alerts.items():
                    category, animal_name = key
                    # Last line of defence: humans can never raise an alert.
                    if category not in ALERT_CATEGORIES or is_human_name(animal_name):
                        continue
                    consecutive_hits[key] = consecutive_hits.get(key, 0) + 1

                    if consecutive_hits[key] < CONFIRMATION_FRAMES:
                        continue

                    now = time.monotonic()
                    previous_alert = last_alert_time.get(key)
                    if (
                        previous_alert is not None
                        and now - previous_alert < ALERT_COOLDOWN_SECONDS
                    ):
                        continue

                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                    safe_name = "".join(
                        char if char.isalnum() or char in ("-", "_") else "_"
                        for char in animal_name.replace(" ", "_")
                    )
                    snapshot_path = (
                        ALERTS_DIR / f"{category}_{safe_name}_{timestamp}.jpg"
                    )

                    if not cv2.imwrite(str(snapshot_path), normal_frame):
                        print("\n[ERROR] Could not save alert snapshot.")
                        continue

                    last_alert_time[key] = now
                    print(
                        f"\n[{category} CONFIRMED] {animal_name} "
                        f"| Confidence: {confidence:.1%}"
                    )

                    threading.Thread(
                        target=send_alert_in_background,
                        args=(
                            category, animal_name, confidence,
                            str(snapshot_path),
                        ),
                        daemon=True,
                    ).start()

            except Exception as error:
                print(f"\nDetection error: {error}")
                normal_frame = frame.copy()
                heatmap_frame = apply_visual_heatmap(frame)

            normal_panel = cv2.resize(normal_frame, (640, 480))
            heatmap_panel = cv2.resize(heatmap_frame, (640, 480))
            add_panel_title(normal_panel, "LIVE CAMERA - NORMAL DETECTION")
            add_panel_title(
                heatmap_panel,
                "VISUAL HEATMAP - NOT TEMPERATURE",
            )

            combined_view = np.hstack((normal_panel, heatmap_panel))
            cv2.imshow(window_name, combined_view)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == 27:
                break

    finally:
        camera.release()
        cv2.destroyAllWindows()
        print("\nCamera closed.")


if __name__ == "__main__":
    main()
