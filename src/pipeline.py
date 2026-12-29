from dataclasses import dataclass
from time import perf_counter

import numpy as np
from ultralytics import YOLO

from src.camera import read_frame
from src.config_loader import SCAN_ZONE_KEYS
from src.detector import Detection, detect_components, result_in_frame, to_detections
from src.roi import crop_to_zone, scan_zone_to_pixels
from src.visualizer import draw_detections, draw_scan_zone


@dataclass(frozen=True)
class DetectionSettings:
    """Resolved settings used by the detection worker."""

    model_id: str
    confidence: float
    image_size: int
    device: str
    camera_index: int
    flip_horizontal: bool
    detection_mode: str                             # mode at start-up: "full_frame" or "scan_zone"
    scan_zone: tuple[float, float, float, float]    # normalized x1, y1, x2, y2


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
        detection_mode=config["detection"]["mode"],
        scan_zone=tuple(config["detection"]["scan_zone"][key] for key in SCAN_ZONE_KEYS),
    )


def warm_up_model(model: YOLO, settings: DetectionSettings) -> None:
    """Run one inference on a blank image, so the first measured frame is not slowed by warm-up."""

    blank_frame = np.zeros((settings.image_size, settings.image_size, 3), dtype=np.uint8)

    detect_components(model, blank_frame, settings.confidence, settings.image_size, settings.device)


def process_frame(camera, model: YOLO, settings: DetectionSettings, use_scan_zone: bool = False) -> FrameResult:
    """Capture one frame, detect components and draw them.

    Full Frame: the model sees the whole frame. Scan Zone: the model sees only the cropped
    zone; the boxes are then moved back to full-frame coordinates, so the detections and the
    drawing always refer to the whole frame that is displayed.
    """

    frame_start = perf_counter()

    frame = read_frame(camera, settings.flip_horizontal)

    zone = None
    model_input = frame
    if use_scan_zone:
        # Computed for every frame, so it follows the actual camera resolution.
        height, width = frame.shape[:2]
        zone = scan_zone_to_pixels(settings.scan_zone, width, height)
        model_input = crop_to_zone(frame, zone)

    inference_start = perf_counter()
    result = detect_components(
        model=model,
        frame=model_input,
        confidence=settings.confidence,
        image_size=settings.image_size,
        device=settings.device
    )
    inference_ms = (perf_counter() - inference_start) * 1000

    if zone is not None:
        result = result_in_frame(result, frame, zone)

    detections = to_detections(result)
    annotated_frame = draw_detections(result)

    if zone is not None:
        annotated_frame = draw_scan_zone(annotated_frame, zone)

    frame_ms = (perf_counter() - frame_start) * 1000

    return FrameResult(annotated_frame, detections, inference_ms, frame_ms)
