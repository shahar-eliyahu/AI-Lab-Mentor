"""Background thread that runs the detection pipeline and sends results to the interface."""

import threading
from dataclasses import dataclass

import numpy as np
from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QImage

from src.camera import open_camera
from src.detector import Detection
from src.performance import FpsMeter, RollingAverage
from src.pipeline import DetectionSettings, process_frame, warm_up_model


@dataclass(frozen=True)
class FrameUpdate:
    """One displayed frame together with the detections drawn on it (always in sync)."""

    image: QImage
    detections: list[Detection]
    inference_ms: float | None   # rolling mean, model.predict only
    frame_ms: float | None       # rolling mean, whole frame in the worker
    processing_fps: float | None  # frames processed per second by the worker


def to_qimage(frame: np.ndarray) -> QImage:
    """Convert a BGR frame to a QImage that owns its own copy of the pixels."""

    frame = np.ascontiguousarray(frame)
    height, width = frame.shape[:2]
    bytes_per_line = frame.strides[0]

    image = QImage(frame.data, width, height, bytes_per_line, QImage.Format.Format_BGR888)

    # copy() detaches the image from the NumPy buffer, which may be freed after this call.
    return image.copy()


class DetectionWorker(QThread):
    """Owns the camera while running. The model is loaded once outside and only used here.

    At most one frame is waiting for the interface at any time: while the interface has not
    called frame_displayed(), newer frames are processed and measured but not sent.

    The detection mode can be switched while running. The loop reads it once at the start of
    each frame, so every frame is processed, drawn and listed in one mode only.
    """

    frame_ready = Signal(object)    # FrameUpdate
    status_changed = Signal(str)    # "Warming up", "Opening camera", "Running"
    error_occurred = Signal(str)

    def __init__(self, model, settings: DetectionSettings, parent=None):
        super().__init__(parent)
        self._model = model
        self._settings = settings
        self._stop_requested = threading.Event()
        self._frame_pending = threading.Event()
        self._scan_zone_enabled = threading.Event()  # set = Scan Zone, clear = Full Frame

    def request_stop(self) -> None:
        """Ask the loop to finish after the current frame (does not block)."""

        self._stop_requested.set()

    def set_scan_zone_enabled(self, enabled: bool) -> None:
        """Choose the detection mode; takes effect from the next frame (does not block)."""

        if enabled:
            self._scan_zone_enabled.set()
        else:
            self._scan_zone_enabled.clear()

    def frame_displayed(self) -> None:
        """Called by the interface after it showed the last frame; allows the next one."""

        self._frame_pending.clear()

    def run(self) -> None:
        camera = None

        try:
            self.status_changed.emit("Warming up")
            warm_up_model(self._model, self._settings)

            self.status_changed.emit("Opening camera")
            camera = open_camera(self._settings.camera_index)

            self.status_changed.emit("Running")
            self._run_loop(camera)

        except Exception as error:
            self.error_occurred.emit(f"{type(error).__name__}: {error}")

        finally:
            if camera is not None:
                camera.release()

    def _run_loop(self, camera) -> None:
        processing_fps = FpsMeter()
        inference_ms = RollingAverage()
        frame_ms = RollingAverage()

        while not self._stop_requested.is_set():
            use_scan_zone = self._scan_zone_enabled.is_set()
            frame_result = process_frame(camera, self._model, self._settings, use_scan_zone)

            processing_fps.tick()
            inference_ms.add(frame_result.inference_ms)
            frame_ms.add(frame_result.frame_ms)

            # Drop this frame if the interface has not shown the previous one yet.
            if self._frame_pending.is_set():
                continue

            self._frame_pending.set()
            self.frame_ready.emit(
                FrameUpdate(
                    image=to_qimage(frame_result.annotated_frame),
                    detections=frame_result.detections,
                    inference_ms=inference_ms.mean(),
                    frame_ms=frame_ms.mean(),
                    processing_fps=processing_fps.fps(),
                )
            )
