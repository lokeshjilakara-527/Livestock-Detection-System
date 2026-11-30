
import cv2
import numpy as np


def summarize_temperature_map(temperatures_c):
    """
    Summarize a 2D array of REAL temperature readings in Celsius.

    temperatures_c must come from a radiometric thermal sensor.
    Ordinary webcam pixels cannot be passed as temperatures.
    """
    temperatures = np.asarray(temperatures_c, dtype=np.float32)

    if temperatures.ndim != 2:
        raise ValueError("Temperature data must be a 2D array.")

    valid = np.isfinite(temperatures)

    if not np.any(valid):
        raise ValueError("No valid temperature readings available.")

    values = temperatures[valid]

    return {
        "minimum_c": float(np.min(values)),
        "maximum_c": float(np.max(values)),
        "average_c": float(np.mean(values)),
        "valid_pixels": int(values.size),
    }


def render_temperature_heatmap(temperatures_c, width=640, height=480):
    """
    Render a real temperature array as a colour heat map.
    This function does not convert webcam images into temperatures.
    """
    temperatures = np.asarray(temperatures_c, dtype=np.float32)

    if temperatures.ndim != 2:
        raise ValueError("Temperature data must be a 2D array.")

    valid = np.isfinite(temperatures)

    if not np.any(valid):
        raise ValueError("No valid temperature readings available.")

    low = float(np.min(temperatures[valid]))
    high = float(np.max(temperatures[valid]))

    # Avoid division by zero when all readings are equal.
    if high == low:
        normalized = np.zeros(temperatures.shape, dtype=np.uint8)
    else:
        scaled = (temperatures - low) / (high - low)
        scaled = np.clip(scaled, 0.0, 1.0)
        scaled[~valid] = 0.0
        normalized = (scaled * 255).astype(np.uint8)

    normalized = cv2.resize(
        normalized,
        (width, height),
        interpolation=cv2.INTER_NEAREST,
    )

    heatmap = cv2.applyColorMap(
        normalized,
        cv2.COLORMAP_INFERNO,
    )

    return heatmap
