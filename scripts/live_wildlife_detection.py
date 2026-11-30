r"""Livestock + wildlife monitoring.

Source (first argument):
  0                        webcam index (try 1, 2 ... for other cameras)
  path\to\video.mp4        video file
  path\to\image.jpg        one image (inspection only, never alerts)
  path\to\folder           all images in a folder, recursive (inspection only)

Alerts (siren + email) are OFF unless you pass --alerts, so testing never
sends email. Keys: q = quit, s = save a snapshot.

Examples:
  python scripts\live_wildlife_detection.py 0 --debug
  python scripts\live_wildlife_detection.py 0 --alerts
  python scripts\live_wildlife_detection.py "C:\clips\farm.mp4"
  python scripts\live_wildlife_detection.py "data\wildlife_classification\test" --limit 300 --no-window
"""
import argparse
import csv
import sys
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision
from PIL import Image
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# ------------------------------ settings -------------------------------
CHECKPOINT = ROOT / "models" / "wildlife_resnet18_best.pth"
DOMESTIC_CANDIDATES = [
    Path(r"C:\Users\lokes\Downloads\runs\detect\runs\livestock_partial_v2\weights\best.pt"),
    ROOT / "models" / "detection" / "livestock_5class.pt",
    ROOT / "runs" / "livestock_yolo11n" / "weights" / "best.pt",
]
DOMESTIC_THRESHOLD = 0.60        # confirmed domestic (green)
DOMESTIC_MAYBE_CONF = 0.25       # weaker domestic hits (yellow) still SUPPRESS wildlife alerts
WILDLIFE_DETECTOR_THRESHOLD = 0.10
ALERT_MIN_DETECTOR_CONF = 0.25   # generic-animal box confidence needed before it may alert
WILDLIFE_CLASSIFIER_THRESHOLD = 0.80
WILDLIFE_MIN_MARGIN = 0.30       # top-1 must beat top-2 by this much
CONFIRM_FRAMES = 3               # consecutive PROCESSED frames
ALERT_COOLDOWN_SECONDS = 300
DETECT_EVERY_N_FRAMES = 3
SUPPRESS_IOU = 0.30              # generic box vs domestic box
SUPPRESS_IOA = 0.60              # share of the generic box lying inside a domestic box
MIN_CROP_PX = 64
CROP_PAD = 0.10
DOMESTIC_SPECIES = {"buffalo", "cow", "goat", "sheep", "camel"}

OUT_DIR = ROOT / "outputs" / "wildlife" / "live"
WINDOW = "Livestock and Wildlife Monitoring"
FONT = cv2.FONT_HERSHEY_SIMPLEX
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
GREEN, YELLOW, ORANGE, RED, GREY = (0, 200, 0), (0, 220, 220), (0, 165, 255), (0, 0, 230), (150, 150, 150)
DEFAULT_CLASSES = [
    "antelope", "badger", "bear", "boar", "chimpanzee", "coyote", "deer", "elephant",
    "fox", "gorilla", "hyena", "leopard", "lion", "orangutan", "otter", "panda",
    "porcupine", "possum", "raccoon", "reindeer", "rhinoceros", "tiger", "wolf"]


def log(msg):
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


# ------------------------------ wildlife classifier --------------------
class WildlifeClassifier:
    def __init__(self, path, device):
        try:
            ckpt = torch.load(path, map_location=device, weights_only=True)
        except Exception:
            ckpt = torch.load(path, map_location=device, weights_only=False)
        names = None
        if isinstance(ckpt, nn.Module):
            model = ckpt
        else:
            state = ckpt
            if isinstance(ckpt, dict):
                for key in ("model_state_dict", "state_dict", "model"):
                    if isinstance(ckpt.get(key), dict):
                        state = ckpt[key]
                        break
                for key in ("class_names", "classes"):
                    if key in ckpt:
                        names = list(ckpt[key])
                        break
                if names is None and isinstance(ckpt.get("class_to_idx"), dict):
                    inv = {v: k for k, v in ckpt["class_to_idx"].items()}
                    names = [inv[i] for i in range(len(inv))]
            state = {k.replace("module.", ""): v for k, v in state.items()}
            model = torchvision.models.resnet18(weights=None)
            if "fc.weight" in state:
                model.fc = nn.Linear(512, state["fc.weight"].shape[0])
            elif "fc.1.weight" in state:
                model.fc = nn.Sequential(nn.Dropout(0.2), nn.Linear(512, state["fc.1.weight"].shape[0]))
            else:
                raise RuntimeError("Unrecognised classifier head in checkpoint")
            model.load_state_dict(state)
        n_out = [m for m in model.modules() if isinstance(m, nn.Linear)][-1].out_features
        if names is None:
            train_dir = ROOT / "data" / "wildlife_classification" / "train"
            folders = sorted(p.name for p in train_dir.iterdir() if p.is_dir()) if train_dir.is_dir() else []
            names = folders if len(folders) == n_out else DEFAULT_CLASSES
        if len(names) != n_out:
            raise RuntimeError(f"Checkpoint has {n_out} outputs but {len(names)} class names")
        self.names = [str(n).lower() for n in names]
        self.model = model.eval().to(device)
        self.device = device
        self.tf = transforms.Compose([
            transforms.Resize((224, 224)), transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
        log(f"Wildlife classifier loaded: {n_out} classes")

    @torch.no_grad()
    def predict(self, crop_bgr, k=3):
        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        x = self.tf(Image.fromarray(rgb)).unsqueeze(0).to(self.device)
        probs = torch.softmax(self.model(x), dim=1)[0].cpu().numpy()
        idx = probs.argsort()[::-1][:k]
        return [(self.names[i], float(probs[i])) for i in idx]


# ------------------------------ loaders --------------------------------
def load_domestic(path_arg):
    from ultralytics import YOLO
    candidates = ([Path(path_arg)] if path_arg else []) + DOMESTIC_CANDIDATES
    for p in candidates:
        if p.is_file():
            model = YOLO(str(p))
            log(f"Domestic detector: {p}")
            log(f"  classes: {model.names}")
            return model
    log("Domestic detector NOT FOUND. Tried: " + "; ".join(str(p) for p in candidates))
    return None


def load_megadetector(device):
    try:
        from PytorchWildlife.models import detection as pw_detection
        det = pw_detection.MegaDetectorV6(version="MDV6-yolov10-c", device=device)
        log("MegaDetector V6 loaded")
        return det
    except Exception as exc:
        log(f"MegaDetector failed to load: {exc}")
        return None


def load_email():
    try:
        from src.intrusion.email_alert import EmailAlertService
        return EmailAlertService()
    except Exception as exc:
        log(f"Email service unavailable: {exc}")
        return None


# ------------------------------ geometry / drawing ----------------------
def overlap(gen, dom):
    """IoU and IoA (share of the generic box that lies inside the domestic box)."""
    ix1, iy1 = max(gen[0], dom[0]), max(gen[1], dom[1])
    ix2, iy2 = min(gen[2], dom[2]), min(gen[3], dom[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    a_gen = max(0.0, gen[2] - gen[0]) * max(0.0, gen[3] - gen[1])
    a_dom = max(0.0, dom[2] - dom[0]) * max(0.0, dom[3] - dom[1])
    union = a_gen + a_dom - inter
    return (inter / union if union > 0 else 0.0), (inter / a_gen if a_gen > 0 else 0.0)


def draw_items(img, items):
    for box, label, color, thick in items:
        x1, y1, x2, y2 = [int(v) for v in box]
        cv2.rectangle(img, (x1, y1), (x2, y2), color, thick)
        (tw, th), _ = cv2.getTextSize(label, FONT, 0.6, 2)
        ty = max(y1, th + 8)
        cv2.rectangle(img, (x1, ty - th - 8), (x1 + tw + 6, ty), color, -1)
        cv2.putText(img, label, (x1 + 3, ty - 4), FONT, 0.6, (0, 0, 0), 2, cv2.LINE_AA)


def draw_status(img, ctx, info, fps, streaks):
    cv2.rectangle(img, (0, 0), (img.shape[1], 62), (0, 0, 0), -1)
    def st(x):
        return "OK" if x else "OFF"
    mega = "ERROR" if (ctx["mega"] is not None and not ctx["mega_ok"]) else st(ctx["mega"])
    l1 = (f"Domestic:{st(ctx['domestic'])}  MegaDetector:{mega}  Classifier:{st(ctx['clf'])}  "
          f"Alerts:{'ON' if ctx['alerts'] else 'OFF'}  {fps:.0f} FPS")
    if info is None:
        l2 = "Starting..."
    elif info["domestic"] + info["maybe"] + info["generic"] == 0:
        l2 = "No animal detected"
    else:
        l2 = (f"Domestic: {info['domestic']} {sorted(set(info['domestic_names']))} | maybe: {info['maybe']} | "
              f"wildlife candidates: {info['wild_candidates']} | suppressed: {info['suppressed']}")
    active = {k: v for k, v in streaks.items() if v > 0}
    if active:
        l2 += "  | streak " + ", ".join(f"{k} {v}/{CONFIRM_FRAMES}" for k, v in active.items())
    cv2.putText(img, l1, (8, 22), FONT, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(img, l2, (8, 48), FONT, 0.6, (0, 255, 255), 1, cv2.LINE_AA)


# ------------------------------ per-frame processing --------------------
def process_frame(frame, ctx, frame_no, source_name):
    items, qualifying = [], []
    info = {"domestic": 0, "maybe": 0, "generic": 0, "suppressed": 0,
            "wild_candidates": 0, "people": 0, "domestic_names": []}
    h, w = frame.shape[:2]
    dom_boxes = []

    if ctx["domestic"] is not None:
        res = ctx["domestic"].predict(frame, conf=DOMESTIC_MAYBE_CONF, imgsz=ctx["imgsz"],
                                      device=ctx["ydev"], verbose=False)[0]
        for b in res.boxes:
            box = tuple(float(v) for v in b.xyxy[0].tolist())
            conf = float(b.conf[0])
            name = str(res.names[int(b.cls[0])]).lower()
            dom_boxes.append(box)
            if conf >= ctx["dom_thr"]:
                info["domestic"] += 1
                info["domestic_names"].append(name)
                items.append((box, f"{name} {conf:.0%}", GREEN, 3))
            else:
                info["maybe"] += 1
                items.append((box, f"maybe {name} {conf:.0%}", YELLOW, 1))

    if ctx["mega"] is not None and ctx["mega_ok"]:
        try:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            out = ctx["mega"].single_image_detection(rgb, det_conf_thres=WILDLIFE_DETECTOR_THRESHOLD)
            det = out["detections"]
            n = len(det.xyxy)
            cids = det.class_id if det.class_id is not None else [0] * n
            confs = det.confidence if det.confidence is not None else [1.0] * n
            generic = list(zip(det.xyxy, confs, cids))
        except Exception:
            log("MegaDetector call failed (disabled for this run):\n" + traceback.format_exc())
            ctx["mega_ok"] = False
            generic = []

        for xyxy, dconf, cid in generic:
            box = tuple(float(v) for v in xyxy)
            dconf = float(dconf)
            if int(cid) != 0:                      # 0 = animal; 1 = person, 2 = vehicle
                info["people"] += 1
                items.append((box, f"person/vehicle (ignored) {dconf:.0%}", GREY, 1))
                continue
            info["generic"] += 1
            best_iou = best_ioa = 0.0
            for d in dom_boxes:
                i, a = overlap(box, d)
                best_iou, best_ioa = max(best_iou, i), max(best_ioa, a)
            if best_iou >= SUPPRESS_IOU or best_ioa >= SUPPRESS_IOA:
                info["suppressed"] += 1
                continue
            if ctx["clf"] is None:
                items.append((box, f"animal (no classifier) {dconf:.0%}", GREY, 1))
                continue
            x1, y1, x2, y2 = box
            pw, ph = (x2 - x1) * CROP_PAD, (y2 - y1) * CROP_PAD
            cx1, cy1 = max(int(x1 - pw), 0), max(int(y1 - ph), 0)
            cx2, cy2 = min(int(x2 + pw), w), min(int(y2 + ph), h)
            crop = frame[cy1:cy2, cx1:cx2]
            if crop.size == 0 or min(crop.shape[:2]) < MIN_CROP_PX:
                items.append((box, f"animal? too small {dconf:.0%}", GREY, 1))
                continue
            top = ctx["clf"].predict(crop)
            (n1, p1), (_, p2) = top[0], top[1]
            ok = (p1 >= WILDLIFE_CLASSIFIER_THRESHOLD and (p1 - p2) >= WILDLIFE_MIN_MARGIN
                  and dconf >= ALERT_MIN_DETECTOR_CONF)
            info["wild_candidates"] += 1
            if ok:
                items.append((box, f"WILD? {n1} {p1:.0%}", RED, 3))
                qualifying.append((n1, p1, dconf, box, crop))
            else:
                items.append((box, f"uncertain: {n1} {p1:.0%}", ORANGE, 2))
            ctx["writer"].writerow([datetime.now().isoformat(timespec="seconds"), source_name, frame_no,
                                    f"{dconf:.3f}", *[int(v) for v in box], crop.shape[1], crop.shape[0],
                                    top[0][0], f"{top[0][1]:.3f}", top[1][0], f"{top[1][1]:.3f}",
                                    top[2][0], f"{top[2][1]:.3f}", int(ok)])
            if ctx["debug"]:
                d = OUT_DIR / "debug"
                d.mkdir(parents=True, exist_ok=True)
                stamp = f"{datetime.now():%H%M%S}_{frame_no}_{n1}_{p1:.2f}"
                cv2.imwrite(str(d / f"crop_{stamp}.jpg"), crop)
                cv2.imwrite(str(d / f"frame_{stamp}.jpg"), frame)
    return items, info, qualifying


# ------------------------------ alerts ----------------------------------
def siren():
    try:
        import winsound
        for _ in range(3):
            winsound.Beep(1200, 250)
            winsound.Beep(800, 250)
    except Exception as exc:
        log(f"Siren unavailable: {exc}")


def send_email(service, subject, message):
    def run():
        try:
            service.send_alert(subject, message)
            log("Email alert sent")
        except Exception as exc:
            log(f"Email failed: {exc}")
    threading.Thread(target=run, daemon=True).start()


def trigger_alert(species, prob, frame, items, crop, ctx):
    stamp = f"{datetime.now():%Y%m%d_%H%M%S}"
    annotated = frame.copy()
    draw_items(annotated, items)
    path = OUT_DIR / f"alert_{species}_{stamp}.jpg"
    cv2.imwrite(str(path), annotated)
    cv2.imwrite(str(OUT_DIR / f"alert_{species}_{stamp}_crop.jpg"), crop)
    log(f"ALERT: possible {species} ({prob:.0%}). Evidence: {path}")
    threading.Thread(target=siren, daemon=True).start()
    if ctx["email"] is not None:
        msg = (f"Possible wildlife intrusion: {species}\n"
               f"Time: {datetime.now():%Y-%m-%d %H:%M:%S}\n"
               f"Classifier confidence: {prob:.0%} (threshold {WILDLIFE_CLASSIFIER_THRESHOLD:.0%}, "
               f"confirmed in {CONFIRM_FRAMES} consecutive checks)\n"
               f"Evidence image: {path}\n\n"
               "This is a model prediction, not a verified identification. Please check the image.")
        send_email(ctx["email"], f"Wildlife alert: possible {species}", msg)


# ------------------------------ main ------------------------------------
def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("source", nargs="?", default="0")
    ap.add_argument("--domestic-weights")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--domestic-conf", type=float, default=DOMESTIC_THRESHOLD)
    ap.add_argument("--every", type=int, default=DETECT_EVERY_N_FRAMES)
    ap.add_argument("--alerts", action="store_true", help="enable siren + email (live/video only)")
    ap.add_argument("--debug", action="store_true", help="save every crop and frame that reaches the classifier")
    ap.add_argument("--no-window", action="store_true")
    ap.add_argument("--delay", type=int, default=None, help="ms per image (0 = wait for a key)")
    ap.add_argument("--limit", type=int, default=0)
    return ap.parse_args()


def run_images(paths, root, ctx, args):
    tally = {"n": 0, "dom": 0, "wild": 0, "none": 0, "labelled": 0, "correct": 0}
    delay = args.delay if args.delay is not None else (0 if len(paths) == 1 else 700)
    for p in paths:
        img = cv2.imread(str(p))
        if img is None:
            continue
        items, info, qual = process_frame(img, ctx, 0, p.name)
        tally["n"] += 1
        tally["dom"] += int(info["domestic"] > 0)
        tally["wild"] += int(len(qual) > 0)
        tally["none"] += int(info["domestic"] + info["maybe"] + info["generic"] == 0)
        truth = p.parent.name.lower() if root is not None and p.parent != root else None
        if truth and truth in (ctx["clf"].names if ctx["clf"] else []):
            tally["labelled"] += 1
            tally["correct"] += int(any(q[0] == truth for q in qual))
        top = max(qual, key=lambda q: q[1])[0] if qual else "-"
        print(f"{p.name:<40} domestic={info['domestic']} maybe={info['maybe']} "
              f"generic={info['generic']} suppressed={info['suppressed']} "
              f"wild_candidates={info['wild_candidates']} qualifying={top}"
              + ("  [WOULD ALERT if live]" if qual else ""))
        shown = img.copy()
        draw_items(shown, items)
        draw_status(shown, ctx, info, 0, {})
        cv2.imwrite(str(OUT_DIR / f"test_{p.stem}.jpg"), shown)
        if not args.no_window:
            cv2.imshow(WINDOW, shown)
            if cv2.waitKey(delay) & 0xFF == ord("q"):
                break
    n = max(tally["n"], 1)
    print("\n=== SUMMARY (measured on these images only) ===")
    print(f"Images processed                  : {tally['n']}")
    print(f"With a confirmed domestic animal  : {tally['dom']} ({tally['dom'] / n:.0%})")
    print(f"With a wildlife alert candidate   : {tally['wild']} ({tally['wild'] / n:.0%})")
    print(f"With no animal found              : {tally['none']} ({tally['none'] / n:.0%})")
    if tally["labelled"]:
        print(f"Wildlife images where the right species qualified: {tally['correct']}/{tally['labelled']} "
              f"({tally['correct'] / tally['labelled']:.0%})")
    print("On a folder of DOMESTIC images, 'wildlife alert candidate' counts false alarms.")


def run_stream(cap, ctx, args, source_name):
    frame_no, fps, t_prev = 0, 0.0, time.perf_counter()
    last_items, last_info = [], None
    streaks, last_alert, warned = {}, {}, set()
    while True:
        ok, frame = cap.read()
        if not ok:
            log("No more frames (end of video or camera read failed)")
            break
        if frame_no % max(args.every, 1) == 0:
            items, info, qual = process_frame(frame, ctx, frame_no, source_name)
            last_items, last_info = items, info
            best = {}
            for sp, prob, _, _, crop in qual:
                if sp not in best or prob > best[sp][0]:
                    best[sp] = (prob, crop)
            for sp in list(streaks):
                if sp not in best:
                    streaks[sp] = 0              # streak must be consecutive
            for sp, (prob, crop) in best.items():
                streaks[sp] = streaks.get(sp, 0) + 1
                if streaks[sp] < CONFIRM_FRAMES:
                    continue
                if not ctx["alerts"]:
                    if sp not in warned:
                        log(f"Confirmed {sp} ({prob:.0%}) but alerts are OFF (use --alerts)")
                        warned.add(sp)
                elif time.time() - last_alert.get(sp, 0) >= ALERT_COOLDOWN_SECONDS:
                    last_alert[sp] = time.time()
                    trigger_alert(sp, prob, frame, items, crop, ctx)
        now = time.perf_counter()
        fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-6) if fps else 1 / max(now - t_prev, 1e-6)
        t_prev = now
        shown = frame.copy()
        draw_items(shown, last_items)
        draw_status(shown, ctx, last_info, fps, streaks)
        if not args.no_window:
            cv2.imshow(WINDOW, shown)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord("s"):
                snap = OUT_DIR / f"snapshot_{datetime.now():%H%M%S}.jpg"
                cv2.imwrite(str(snap), shown)
                log(f"Saved {snap}")
        frame_no += 1


def main():
    args = parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""))

    domestic = load_domestic(args.domestic_weights)
    mega = load_megadetector(device)
    clf = None
    try:
        clf = WildlifeClassifier(CHECKPOINT, device)
    except Exception as exc:
        log(f"Wildlife classifier failed to load: {exc}")

    alerts_ok = domestic is not None and mega is not None and clf is not None
    if args.alerts and not alerts_ok:
        log("Alerts DISABLED: all three models must load, otherwise false alarms are likely.")
    email = load_email() if (args.alerts and alerts_ok) else None

    log_path = OUT_DIR / "candidates_log.csv"
    new_file = not log_path.exists()
    log_file = open(log_path, "a", newline="", encoding="utf-8")
    writer = csv.writer(log_file)
    if new_file:
        writer.writerow(["time", "source", "frame", "detector_conf", "x1", "y1", "x2", "y2",
                         "crop_w", "crop_h", "top1", "p1", "top2", "p2", "top3", "p3", "qualifies"])
    ctx = {"domestic": domestic, "mega": mega, "mega_ok": True, "clf": clf, "email": email,
           "alerts": bool(args.alerts and alerts_ok), "imgsz": args.imgsz,
           "ydev": 0 if device == "cuda" else "cpu", "dom_thr": args.domestic_conf,
           "debug": args.debug, "writer": writer}

    src = args.source
    p = Path(src)
    try:
        if not args.no_window:
            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(WINDOW, 1280, 720)
        if src.isdigit():
            cap = cv2.VideoCapture(int(src), cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap = cv2.VideoCapture(int(src))
            if not cap.isOpened():
                log(f"Could not open camera {src}. Try another index.")
                return 1
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            log("Live camera started. Press q to quit.")
            run_stream(cap, ctx, args, f"camera{src}")
            cap.release()
        elif p.is_dir() or p.suffix.lower() in IMAGE_EXT:
            root = p if p.is_dir() else None
            paths = (sorted(q for q in p.rglob("*") if q.suffix.lower() in IMAGE_EXT)
                     if p.is_dir() else [p])
            if args.limit:
                paths = paths[:args.limit]
            if not paths:
                log(f"No images found at {p}")
                return 1
            ctx["alerts"] = False   # still images never alert
            run_images(paths, root, ctx, args)
        elif p.is_file():
            cap = cv2.VideoCapture(str(p))
            if not cap.isOpened():
                log(f"Could not open video {p}")
                return 1
            run_stream(cap, ctx, args, p.name)
            cap.release()
        else:
            log(f"Source not found: {src}")
            return 1
    finally:
        log_file.close()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())