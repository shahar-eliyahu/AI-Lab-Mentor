import cv2
import numpy as np


def open_camera(camera_index: int) -> cv2.VideoCapture:
    """Open the selected camera."""

    camera = cv2.VideoCapture(camera_index)

    if not camera.isOpened():
        camera.release()
        raise RuntimeError(f"Cannot open camera: {camera_index}")

    return camera


def read_frame(
    camera: cv2.VideoCapture,
    flip_horizontal: bool
) -> np.ndarray:
    """Read and orient a frame from the camera."""

    success, frame = camera.read()

    if not success:
        raise RuntimeError("Failed to read camera frame.")

    if flip_horizontal:
        frame = cv2.flip(frame, 1)

    return frame