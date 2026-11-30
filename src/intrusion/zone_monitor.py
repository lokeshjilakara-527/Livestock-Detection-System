
"""Detect tracked animals entering a restricted polygon zone."""

import csv
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np


class ZoneMonitor:
    def __init__(self, zone_points, event_csv):
        """
        zone_points: polygon vertices normalized to 0.0–1.0.
        event_csv: path where intrusion events are recorded.
        """
        if len(zone_points) < 3:
            raise ValueError("A zone polygon needs at least 3 points.")

        self.zone_points = zone_points
        self.event_csv = Path(event_csv)
        self.event_csv.parent.mkdir(parents=True, exist_ok=True)
        self.track_inside = {}

        if not self.event_csv.exists():
            with self.event_csv.open(
                "w", newline="", encoding="utf-8"
            ) as file:
                writer = csv.writer(file)
                writer.writerow([
                    "timestamp",
                    "track_id",
                    "species",
                    "event",
                    "zone",
                ])

    def polygon_for_frame(self, width, height):
        """Convert normalized polygon points into pixel coordinates."""
        return [
            (int(x * width), int(y * height))
            for x, y in self.zone_points
        ]

    def check(self, track_id, species, box, width, height):
        """
        Return True when a track enters the zone.
        Uses the bottom-center of its bounding box.
        """
        polygon = np.array(
            self.polygon_for_frame(width, height),
            dtype=np.int32,
        )

        x1, y1, x2, y2 = box
        foot_x = int((x1 + x2) / 2)
        foot_y = int(y2)

        inside = (
            cv2.pointPolygonTest(
                polygon, (foot_x, foot_y), False
            ) >= 0
        )

        was_inside = self.track_inside.get(track_id, False)
        self.track_inside[track_id] = inside

        if inside and not was_inside:
            with self.event_csv.open(
                "a", newline="", encoding="utf-8"
            ) as file:
                writer = csv.writer(file)
                writer.writerow([
                    datetime.now().astimezone().isoformat(
                        timespec="seconds"
                    ),
                    track_id,
                    species,
                    "ZONE_ENTRY",
                    "restricted_area",
                ])

            return True

        return False
