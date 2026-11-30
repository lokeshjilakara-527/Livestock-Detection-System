"""Run the trained detector on an image, a video file, or a webcam.

Image:   python -m src.run_detection path\\to\\image.jpg
Video:   python -m src.run_detection path\\to\\video.mp4
Webcam:  python -m src.run_detection 0 --show
Video runs also write outputs/predictions/<name>_tracks.csv
"""
import argparse
import csv
import sys
import time
from collections import Counter
from pathlib import Path

import cv2

from src.detection.detector import AnimalDetector, ModelNotAvailableError
from src.utils.visualization import draw_detections

PROJECT_ROOT = Path(__file__).resolve().parents[1]
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def run_image(detector, path: Path, out_dir: Path) -> int:
    frame = cv2.imread(str(path))
    if frame is None:
        print("Could not read image:", path)
        return 1
    detector.detect(frame)  # warm-up call so timing is fair
    start = time.perf_counter()
    dets = detector.detect(frame)
    ms = (time.perf_counter() - start) * 1000
    for d in dets:
        print(f"{d.class_name:<8} conf={d.confidence:.2f} status={d.status:<14} "
              f"box=({d.x1:.0f},{d.y1:.0f},{d.x2:.0f},{d.y2:.0f})")
    ok = sum(1 for d in dets if d.status == "ok")
    print(f"\nDetections: {len(dets)} ({ok} confident). Time: {ms:.1f} ms (detect call only)")
    out_path = out_dir / f"{path.stem}_pred.jpg"
    cv2.imwrite(str(out_path), draw_detections(frame, dets))
    print("Saved:", out_path)
    return 0


def run_video(detector, source: str, out_dir: Path, min_frames: int, show: bool) -> int:
    is_cam = source.isdigit()
    cap = cv2.VideoCapture(int(source) if is_cam else source)
    if not cap.isOpened():
        print("Could not open source:", source)
        return 1
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    stem = f"webcam{source}" if is_cam else Path(source).stem
    writer, out_path = None, None
    if not is_cam:
        out_path = out_dir / f"{stem}_tracked.mp4"
        writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"),
                                 fps_in, (width, height))
    # temporary track id -> info (confident detections only)
    tracks: dict[int, dict] = {}
    frame_idx = 0
    start = time.perf_counter()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            dets = detector.track(frame)
            for d in dets:
                if d.track_id is None or d.status != "ok":
                    continue
                t = tracks.setdefault(d.track_id, {"frames": 0, "first": frame_idx,
                                                   "last": frame_idx, "classes": Counter(),
                                                   "conf_sum": 0.0})
                t["frames"] += 1
                t["last"] = frame_idx
                t["classes"][d.class_name] += 1
                t["conf_sum"] += d.confidence
            # Display only detections that meet the configured confidence threshold.
            display_dets = [d for d in dets if d.status == "ok"]

            drawn = draw_detections(frame, display_dets)
            now = len(display_dets)
            cv2.putText(drawn, f"in frame: {now}", (10, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
            if writer:
                writer.write(drawn)
            if show:
                cv2.imshow("detection (press q to quit)", drawn)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            frame_idx += 1
    finally:
        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()

    elapsed = time.perf_counter() - start
    if frame_idx == 0:
        print("No frames were read.")
        return 1

    rows = []
    for tid, t in sorted(tracks.items()):
        species, votes = t["classes"].most_common(1)[0]
        rows.append({
            "track_id": tid,
            "species": species,
            "species_votes": f"{votes}/{t['frames']}",
            "frames_seen": t["frames"],
            "first_seen_s": round(t["first"] / fps_in, 2),
            "last_seen_s": round(t["last"] / fps_in, 2),
            "mean_confidence": round(t["conf_sum"] / t["frames"], 3),
        })
    stable = [r for r in rows if r["frames_seen"] >= min_frames]
    by_species = Counter(r["species"] for r in stable)

    print(f"\nVideo size / input fps  : {width}x{height} @ {fps_in:.1f}")
    print(f"Frames processed        : {frame_idx}")
    print(f"End-to-end speed        : {frame_idx / elapsed:.1f} FPS (measured, includes drawing)")
    print(f"Distinct track IDs      : {len(rows)}")
    print(f"IDs seen >= {min_frames} frames     : {len(stable)}  <- distinct-animal estimate")
    print(f"By species (stable IDs) : {dict(by_species)}")
    print("\nTrack  Species   Frames  First(s)  Last(s)  MeanConf")
    for r in rows:
        print(f"#{r['track_id']:<5} {r['species']:<9} {r['frames_seen']:<7} "
              f"{r['first_seen_s']:<9} {r['last_seen_s']:<8} {r['mean_confidence']}")
    csv_path = out_dir / f"{stem}_tracks.csv"
    if rows:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer_csv = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer_csv.writeheader()
            writer_csv.writerows(rows)
        print("Track table saved:", csv_path)
    print("\nNote: track IDs are temporary. An animal that leaves view or is hidden may "
          "get a new ID, so this count can be too high. Check it against the video.")
    if out_path:
        print("Saved video:", out_path)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("source", help="image path, video path, or webcam index like 0")
    ap.add_argument("--weights", default=None, help="override weights path")
    ap.add_argument("--min-frames", type=int, default=5)
    ap.add_argument("--show", action="store_true", help="show a live window")
    args = ap.parse_args()

    try:
        detector = AnimalDetector(args.weights)
    except ModelNotAvailableError as exc:
        print(exc)
        return 1

    out_dir = PROJECT_ROOT / "outputs" / "predictions"
    out_dir.mkdir(parents=True, exist_ok=True)
    if Path(args.source).suffix.lower() in IMAGE_EXT:
        return run_image(detector, Path(args.source), out_dir)
    return run_video(detector, args.source, out_dir, args.min_frames, args.show)


if __name__ == "__main__":
    sys.exit(main())