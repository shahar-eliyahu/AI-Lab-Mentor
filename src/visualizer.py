import cv2
import numpy as np


WINDOW_NAME = "AI-Lab-Mentor"


def show_frame(frame: np.ndarray, delay: int = 1) -> int:
    """Display a frame and return the pressed key."""

    cv2.imshow(WINDOW_NAME, frame)

    return cv2.waitKey(delay) & 0xFF


def is_window_open() -> bool:
    """Check whether the display window is still open."""

    try:
        return cv2.getWindowProperty(
            WINDOW_NAME, cv2.WND_PROP_VISIBLE
        ) >= 1

    except cv2.error:
        return False


def close_windows() -> None:
    """Close all OpenCV windows."""

    cv2.destroyAllWindows()


def create_window(frame: np.ndarray) -> None:
    """Create a resizable window at the original frame size."""

    height, width = frame.shape[:2]

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, width, height)