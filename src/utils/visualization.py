"""Drawing helpers for detections."""
import cv2

GREEN = (0, 200, 0)
ORANGE = (0, 165, 255)


def draw_detections(frame, detections):
    out = frame.copy()
    for d in detections:
        color = GREEN if d.status == "ok" else ORANGE
        p1, p2 = (int(d.x1), int(d.y1)), (int(d.x2), int(d.y2))
        cv2.rectangle(out, p1, p2, color, 2)
        label = f"{d.class_name} {d.confidence:.2f}"
        if d.track_id is not None:
            label = f"#{d.track_id} " + label
        if d.status != "ok":
            label += " (low conf)"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        y = max(p1[1], th + 6)
        cv2.rectangle(out, (p1[0], y - th - 6), (p1[0] + tw + 4, y), color, -1)
        cv2.putText(out, label, (p1[0] + 2, y - 4), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (0, 0, 0), 1, cv2.LINE_AA)
    return out