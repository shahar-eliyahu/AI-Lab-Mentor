import cv2
import numpy as np
from ultralytics.engine.results import Results


SCAN_ZONE_COLOR = (250, 165, 96)  # BGR of #60a5fa, the light blue of the interface
OUTSIDE_BRIGHTNESS = 0.5          # pixels outside the Scan Zone keep half their brightness


def draw_detections(result: Results) -> np.ndarray:
    """Draw detected components on the frame."""

    return result.plot()


def draw_scan_zone(frame: np.ndarray, zone: tuple[int, int, int, int]) -> np.ndarray:
    """Darken the frame outside the zone and outline the zone; returns a new image."""

    x1, y1, x2, y2 = zone

    output = cv2.convertScaleAbs(frame, alpha=OUTSIDE_BRIGHTNESS)  # darkened copy
    output[y1:y2, x1:x2] = frame[y1:y2, x1:x2]                    # zone keeps full brightness

    # Thicker lines for larger frames, so the outline stays visible after the view scales it.
    thickness = max(2, round(max(frame.shape[:2]) / 400))
    # cv2.rectangle takes the last pixel inside the zone (inclusive), hence x2 - 1 and y2 - 1.
    cv2.rectangle(output, (x1, y1), (x2 - 1, y2 - 1), SCAN_ZONE_COLOR, thickness)

    return output
