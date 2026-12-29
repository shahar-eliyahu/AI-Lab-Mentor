from dataclasses import dataclass
from time import perf_counter

import numpy as np
from ultralytics import YOLO

from src.camera import read_frame
from src.detector import Detection, detect_components, to_detections
from src.visualizer import draw_detections


@dataclass(frozen=True)
class DetectionSettings:
    """Resolved settings used by the detection worker."""

    model_id: str
    confidence: float
    image_size: int
    device: str
    camera_index: int
    flip_horizontal: bool


@dataclass(frozen=True)
class FrameResult:
    """Everything produced for one camera frame."""

    annotated_frame: np.ndarray
    detections: list[Detection]
    inference_ms: float  # model.predict only (preprocess, inference, postprocess)
    frame_ms: float      # whole frame: capture, inference, conversion and drawing


def build_settings(config: dict, model_record: dict, confidence: float, device: str) -> DetectionSettings:
    """Collect the resolved settings in one object."""

    return DetectionSettings(
        model_id=model_record["model_id"],
        confidence=confidence,
        image_size=config["inference"]["image_size"],
        device=device,
        camera_index=config["camera"]["index"],
        flip_horizontal=config["camera"]["flip_horizontal"],
    )


def warm_up_model(model: YOLO, settings: DetectionSettings) -> None:
    """Run one inference on a blank image, so the first measured frame is not slowed by warm-up."""

    blank_frame = np.zeros((settings.image_size, settings.image_size, 3), dtype=np.uint8)

    detect_components(model, blank_frame, settings.confidence, settings.image_size, settings.device)


def process_frame(camera, model: YOLO, settings: DetectionSettings) -> FrameResult:
    """Capture one frame, detect components and draw them."""

    frame_start = perf_counter()

    frame = read_frame(camera, settings.flip_horizontal)

    inference_start = perf_counter()
    result = detect_components(
        model=model,
        frame=frame,
        confidence=settings.confidence,
        image_size=settings.image_size,
        device=settings.device
    )
    inference_ms = (perf_counter() - inference_start) * 1000

    detections = to_detections(result)
    annotated_frame = draw_detections(result)

    frame_ms = (perf_counter() - frame_start) * 1000

    return FrameResult(annotated_frame, detections, inference_ms, frame_ms)

