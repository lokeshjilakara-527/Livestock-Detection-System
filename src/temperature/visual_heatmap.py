
import cv2
import numpy as np


def apply_visual_heatmap(frame, alpha=0.92):
    """
    Generate an intense thermal-style visual effect.

    IMPORTANT:
    This is a false-colour effect from an ordinary camera.
    It does NOT measure actual temperature.
    """
    if frame is None or frame.size == 0:
        raise ValueError("Input frame is empty.")

    # 1. Convert to grayscale.
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # 2. Strong local contrast enhancement.
    clahe = cv2.createCLAHE(
        clipLimit=4.0,
        tileGridSize=(8, 8)
    )
    enhanced = clahe.apply(gray)

    # 3. Increase contrast and intensity.
    enhanced = cv2.convertScaleAbs(
        enhanced,
        alpha=1.65,
        beta=-45
    )

    # 4. Create stronger bright/dark separation.
    enhanced = cv2.GaussianBlur(
        enhanced,
        (3, 3),
        0
    )

    # 5. Apply a vivid thermal colour palette.
    thermal = cv2.applyColorMap(
        enhanced,
        cv2.COLORMAP_INFERNO
    )

    # 6. Add a little original detail without washing out colours.
    result = cv2.addWeighted(
        thermal,
        alpha,
        frame,
        1.0 - alpha,
        0
    )

    # 7. Sharpen the final image for more visible detail.
    blurred = cv2.GaussianBlur(result, (0, 0), 2.0)

    result = cv2.addWeighted(
        result,
        1.5,
        blurred,
        -0.5,
        0
    )

    return result
