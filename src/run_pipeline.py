
"""Detect, track, identify animals, and monitor restricted-zone entry.

Examples:
    python -m src.run_pipeline path\to\video.mp4
    python -m src.run_pipeline path\to\video.mp4 --save-crops
    python -m src.run_pipeline 0 --show
"""

import argparse
import csv
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from src.detection.detector import AnimalDetector, ModelNotAvailableError
from src.identification.animal_registry import AnimalRegistry
from src.identification.embedding_extractor import (
    EmbeddingExtractor,
    resolve_device,
)
from src.identification.identity_matcher import IdentityMatcher
from src.intrusion.email_alert import EmailAlertService
from src.intrusion.zone_monitor import ZoneMonitor
from src.utils.config_loader import PROJECT_ROOT, load_yaml

GREEN = (0, 200, 0)
ORANGE = (0, 165, 255)
GREY = (160, 160, 160)
RED = (0, 0, 255)


def new_track(frame_idx):
    return {
        "frames": 0,
        "first": frame_idx,
        "last": frame_idx,
        "classes": Counter(),
        "conf_sum": 0.0,
        "votes": Counter(),
        "best_sim": 0.0,
        "crops": 0,
    }


def track_identity(track, votes_required):
    """Return a registered identity only when enough votes agree."""
    registered = Counter({
        key: value
        for key, value in track["votes"].items()
        if key != "UNKNOWN"
    })

    if registered:
        animal_id, count = registered.most_common(1)[0]
        if count >= votes_required and count > track["votes"]["UNKNOWN"]:
            return animal_id

    return None


def draw_label(image, box, text, color):
    x1, y1, x2, y2 = [int(value) for value in box]
    cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)

    (text_width, text_height), _ = cv2.getTextSize(
        text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1
    )
    y = max(y1, text_height + 8)

    cv2.rectangle(
        image,
        (x1, y - text_height - 8),
        (x1 + text_width + 6, y),
        color,
        -1,
    )
    cv2.putText(
        image,
        text,
        (x1 + 3, y - 4),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 0, 0),
        1,
        cv2.LINE_AA,
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Livestock detection, identity and intrusion monitoring"
    )
    parser.add_argument("source", help="Video path or webcam index, e.g. 0")
    parser.add_argument("--weights", default=None)
    parser.add_argument("--min-frames", type=int, default=5)
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--save-crops", action="store_true")
    args = parser.parse_args()

    try:
        detector = AnimalDetector(args.weights)
    except ModelNotAvailableError as exc:
        print(exc)
        return 1

    reid = load_yaml("reid.yaml")
    profiles = AnimalRegistry().load_profiles()

    matcher = None
    extractor = None

    if profiles:
        extractor = EmbeddingExtractor(
            resolve_device(load_yaml("detection.yaml")["device"])
        )
        matcher = IdentityMatcher(
            profiles,
            reid["match_threshold"],
            reid["margin"],
        )

    print(
        f"Registered animals loaded: {len(profiles)}"
        + (
            ""
            if profiles
            else " (identity matching is OFF; register animals first)"
        )
    )

    names = {profile.animal_id: profile.name for profile in profiles}

    email_alert = EmailAlertService()

    is_camera = args.source.isdigit()
    source = int(args.source) if is_camera else args.source
    capture = cv2.VideoCapture(source)

    if not capture.isOpened():
        print("Could not open source:", args.source)
        return 1

    fps_in = capture.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

    output_dir = PROJECT_ROOT / "outputs" / "predictions"
    output_dir.mkdir(parents=True, exist_ok=True)

    stem = f"webcam{args.source}" if is_camera else Path(args.source).stem
    video_path = output_dir / f"{stem}_pipeline.mp4"

    video_writer = None

    if not is_camera:
        video_writer = cv2.VideoWriter(
            str(video_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps_in,
            (width, height),
        )

        if not video_writer.isOpened():
            capture.release()
            print("Could not create output video:", video_path)
            return 1

    crop_root = PROJECT_ROOT / "outputs" / "crops"

    # PLACEHOLDER polygon. Adjust to your actual camera view.
    # Coordinates are normalized from 0.0 to 1.0.
    zone_points = [
        (0.60, 0.25),
        (0.95, 0.25),
        (0.95, 0.90),
        (0.60, 0.90),
    ]

    zone_monitor = ZoneMonitor(
        zone_points=zone_points,
        event_csv=output_dir / "zone_events.csv",
    )

    min_crop_track_frames = 10
    min_crop_confidence = 0.70
    min_crop_size = 80

    tracks = {}
    frame_idx = 0
    start_time = time.perf_counter()

    try:
        while True:
            ok, frame = capture.read()

            if not ok:
                break

            detections = detector.track(frame)
            drawn = frame.copy()
            in_frame = Counter()

            zone_polygon = zone_monitor.polygon_for_frame(width, height)
            polygon_array = np.array(zone_polygon, dtype=np.int32)

            cv2.polylines(
                drawn,
                [polygon_array],
                True,
                RED,
                4,
            )
            cv2.putText(
                drawn,
                "RESTRICTED ZONE",
                zone_polygon[0],
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                RED,
                2,
                cv2.LINE_AA,
            )

            for detection in detections:
                box = (
                    detection.x1,
                    detection.y1,
                    detection.x2,
                    detection.y2,
                )

                if detection.status != "ok" or detection.track_id is None:
                    cv2.rectangle(
                        drawn,
                        (int(detection.x1), int(detection.y1)),
                        (int(detection.x2), int(detection.y2)),
                        GREY,
                        1,
                    )
                    continue

                track_id = detection.track_id
                track = tracks.setdefault(
                    track_id, new_track(frame_idx)
                )

                track["frames"] += 1
                track["last"] = frame_idx

                species = detection.class_name.lower()
                track["classes"][species] += 1
                track["conf_sum"] += detection.confidence

                # Check for a new restricted-zone entry.
                entered_zone = zone_monitor.check(
                    track_id=track_id,
                    species=species,
                    box=box,
                    width=width,
                    height=height,
                )

                if entered_zone:
                    alert_message = (
                        "An animal entered the restricted zone.\n\n"
                        f"Species: {detection.class_name}\n"
                        f"Track ID: {track_id}\n"
                        f"Frame: {frame_idx}\n"
                        f"Video source: {args.source}\n"
                    )

                    print(
                        f"ALERT: {detection.class_name} "
                        f"track {track_id} entered the restricted zone "
                        f"at frame {frame_idx}"
                    )

                    # Attempt to send the email for this entry event.
                    email_alert.send_alert(
                        subject=(
                            f"LiveStock Alert: "
                            f"{detection.class_name} Intrusion"
                        ),
                        message=alert_message,
                    )

                # Safely crop the detected animal.
                x1 = max(int(detection.x1), 0)
                y1 = max(int(detection.y1), 0)
                x2 = min(int(detection.x2), width)
                y2 = min(int(detection.y2), height)

                box_width = x2 - x1
                box_height = y2 - y1

                crop_image = None

                if box_width > 0 and box_height > 0:
                    crop_image = frame[y1:y2, x1:x2]

                # Perform registered-animal identity matching.
                if (
                    crop_image is not None
                    and crop_image.size > 0
                    and matcher is not None
                    and box_width >= reid["min_crop_px"]
                    and box_height >= reid["min_crop_px"]
                    and (
                        track["frames"] == 1
                        or frame_idx
                        % reid["identify_every_n_frames"] == 0
                    )
                ):
                    result = matcher.match(
                        extractor.embed_bgr(crop_image),
                        species,
                    )

                    vote = (
                        result.animal_id
                        if result.status == "registered"
                        else "UNKNOWN"
                    )
                    track["votes"][vote] += 1
                    track["best_sim"] = max(
                        track["best_sim"], result.similarity
                    )

                crop_height = (
                    crop_image.shape[0]
                    if crop_image is not None
                    else 0
                )
                crop_width = (
                    crop_image.shape[1]
                    if crop_image is not None
                    else 0
                )

                # Save only sufficiently large, confident crops.
                if (
                    args.save_crops
                    and crop_image is not None
                    and crop_image.size > 0
                    and track["frames"] >= min_crop_track_frames
                    and detection.confidence >= min_crop_confidence
                    and crop_width >= min_crop_size
                    and crop_height >= min_crop_size
                    and track["crops"] < 8
                    and track["frames"] % 40 == 1
                ):
                    crop_dir = crop_root / f"track_{track_id}"
                    crop_dir.mkdir(parents=True, exist_ok=True)

                    crop_path = crop_dir / f"{frame_idx:06d}.jpg"

                    if cv2.imwrite(str(crop_path), crop_image):
                        track["crops"] += 1

                shown_species = track["classes"].most_common(1)[0][0]
                in_frame[shown_species] += 1

                animal_id = (
                    track_identity(track, reid["votes_required"])
                    if matcher
                    else None
                )

                if animal_id:
                    label = (
                        f"#{track_id} {shown_species} "
                        f"{names.get(animal_id, animal_id)} ({animal_id})"
                    )
                    color = GREEN
                elif matcher:
                    label = f"#{track_id} {shown_species} UNKNOWN"
                    color = ORANGE
                else:
                    label = f"#{track_id} {shown_species}"
                    color = GREEN

                draw_label(drawn, box, label, color)

            summary = ", ".join(
                f"{species} {count}"
                for species, count in sorted(in_frame.items())
            ) or "none"

            cv2.putText(
                drawn,
                "in frame: " + summary,
                (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

            if video_writer:
                video_writer.write(drawn)

            if args.show:
                cv2.imshow("Livestock pipeline (q to quit)", drawn)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            frame_idx += 1

    finally:
        capture.release()

        if video_writer:
            video_writer.release()

        cv2.destroyAllWindows()

    if frame_idx == 0:
        print("No frames were read.")
        return 1

    elapsed = max(time.perf_counter() - start_time, 1e-9)
    rows = []

    for track_id, track in sorted(tracks.items()):
        animal_id = (
            track_identity(track, reid["votes_required"])
            if matcher
            else None
        )

        rows.append({
            "track_id": track_id,
            "species": track["classes"].most_common(1)[0][0],
            "identity": (
                (animal_id or "UNKNOWN")
                if matcher
                else "not_checked"
            ),
            "name": names.get(animal_id, "") if animal_id else "",
            "frames_seen": track["frames"],
            "first_seen_s": round(track["first"] / fps_in, 2),
            "last_seen_s": round(track["last"] / fps_in, 2),
            "mean_confidence": round(
                track["conf_sum"] / track["frames"], 3
            ),
            "best_similarity": round(track["best_sim"], 3),
        })

    stable_tracks = [
        row for row in rows
        if row["frames_seen"] >= args.min_frames
    ]

    print(
        f"\nVideo: {width}x{height} @ {fps_in:.1f} fps | "
        f"frames: {frame_idx} | "
        f"speed: {frame_idx / elapsed:.1f} FPS (end to end)"
    )
    print(
        f"Stable tracks (>= {args.min_frames} frames): "
        f"{len(stable_tracks)} by species: "
        f"{dict(Counter(row['species'] for row in stable_tracks))}"
    )

    print(
        "\nTrack  Species  Identity   Name        Frames  "
        "First(s)  Last(s)  Conf   BestSim"
    )

    for row in rows:
        print(
            f"#{row['track_id']:<5} "
            f"{row['species']:<8} "
            f"{row['identity']:<10} "
            f"{row['name']:<11} "
            f"{row['frames_seen']:<7} "
            f"{row['first_seen_s']:<9} "
            f"{row['last_seen_s']:<8} "
            f"{row['mean_confidence']:<6} "
            f"{row['best_similarity']}"
        )

    if rows:
        csv_path = output_dir / f"{stem}_pipeline.csv"

        with csv_path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(
                file, fieldnames=list(rows[0].keys())
            )
            writer.writeheader()
            writer.writerows(rows)

        print("\nTrack table:", csv_path)

    print("\nZone events:", output_dir / "zone_events.csv")

    if video_writer is not None:
        print("Video:", video_path)

    print("Note: track numbers are temporary.")
    print("Zone coordinates are placeholders; configure them for your camera.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
