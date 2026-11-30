
from pathlib import Path
import cv2
import csv
from datetime import datetime

# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

VIDEOS = {
    "COW002": {
        "name": "Lakshmi",
        "path": Path(r"C:\Users\lokes\Downloads\Lakshmi.mp4"),
    },
    "COW369": {
        "name": "Laxman",
        "path": Path(r"C:\Users\lokes\Downloads\Laxman.mp4"),
    },
}

OUTPUT_ROOT = ROOT / "data" / "identity_v2" / "extracted_videos"

INTERVAL_SECONDS = 1
JPEG_QUALITY = 95


# --------------------------------------------------
# VIDEO EXTRACTION
# --------------------------------------------------

def extract_frames(animal_id, animal_name, video_path):

    print("\n" + "=" * 55)
    print(f"Animal: {animal_id} - {animal_name}")
    print(f"Video: {video_path}")
    print("=" * 55)

    if not video_path.exists():
        print(f"ERROR: Video not found: {video_path}")
        return

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print("ERROR: Could not open video.")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if fps <= 0 or total_frames <= 0:
        print("ERROR: Invalid video information.")
        cap.release()
        return

    duration = total_frames / fps
    frame_interval = max(1, round(fps * INTERVAL_SECONDS))

    session = datetime.now().strftime("%Y%m%d_%H%M%S")

    output_dir = (
        OUTPUT_ROOT
        / animal_id
        / f"{animal_name}_{session}"
    )

    output_dir.mkdir(parents=True, exist_ok=False)

    metadata_path = output_dir / "frames_metadata.csv"

    print(f"FPS: {fps:.2f}")
    print(f"Total frames: {total_frames}")
    print(f"Duration: {duration:.2f} seconds")
    print(f"Extraction interval: {INTERVAL_SECONDS} seconds")
    print(f"Output: {output_dir}")

    saved = 0

    with open(metadata_path, "w", newline="", encoding="utf-8") as csvfile:

        writer = csv.writer(csvfile)

        writer.writerow([
            "animal_id",
            "animal_name",
            "source_video",
            "frame_number",
            "timestamp_seconds",
            "image_filename",
        ])

        frame_number = 0

        while True:

            success, frame = cap.read()

            if not success:
                break

            if frame_number % frame_interval == 0:

                timestamp = frame_number / fps
                timestamp_ms = round(timestamp * 1000)

                filename = (
                    f"{animal_name}_"
                    f"t{timestamp_ms:010d}ms_"
                    f"f{frame_number:08d}.jpg"
                )

                output_path = output_dir / filename

                written = cv2.imwrite(
                    str(output_path),
                    frame,
                    [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]
                )

                if written:

                    writer.writerow([
                        animal_id,
                        animal_name,
                        video_path.name,
                        frame_number,
                        round(timestamp, 3),
                        filename,
                    ])

                    saved += 1

            frame_number += 1

    cap.release()

    print(f"Frames saved: {saved}")
    print(f"Metadata: {metadata_path}")
    print("Extraction completed.")


# --------------------------------------------------
# MAIN
# --------------------------------------------------

if __name__ == "__main__":

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    for animal_id, details in VIDEOS.items():

        extract_frames(
            animal_id=animal_id,
            animal_name=details["name"],
            video_path=details["path"],
        )

    print("\nAll video extraction tasks finished.")

