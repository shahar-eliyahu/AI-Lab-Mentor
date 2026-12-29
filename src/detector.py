from dataclasses import dataclass

import numpy as np
from ultralytics import YOLO
from ultralytics.engine.results import Results

from src.roi import boxes_to_frame


@dataclass(frozen=True)
class Detection:
    """One detected component, independent of Ultralytics types."""

    class_name: str
    confidence: float
    box: tuple[int, int, int, int]  # x1, y1, x2, y2 in frame pixels


def detect_components(
    model: YOLO,
    frame: np.ndarray,
    confidence: float,
    image_size: int,
    device: str
) -> Results:
    """Detect electronic components in a single frame."""

    results = model.predict(
        source=frame,
        conf=confidence,
        imgsz=image_size,
        device=device,
        verbose=False,
        save=False
    )

    return results[0]


def result_in_frame(result: Results, frame: np.ndarray, zone: tuple[int, int, int, int]) -> Results:
    """Turn a result for a cropped zone into a result for the whole frame.

    Ultralytics already maps boxes from its letterboxed input back to the image it was given
    (the crop). Only the zone's offset is added here, so boxes, names and drawing all refer
    to the full frame.
    """

    # One row per box: x1, y1, x2, y2, confidence, class. Boxes.cpu().numpy() works whether the
    # boxes are a GPU tensor (real predictions) or already a NumPy array.
    crop_boxes = result.boxes.cpu().numpy().data

    return Results(
        orig_img=frame,
        path=result.path,
        names=result.names,
        boxes=boxes_to_frame(crop_boxes, zone),
    )


def to_detections(result: Results) -> list[Detection]:
    """Convert a YOLO result to plain detections, highest confidence first."""

    class_ids = result.boxes.cls.tolist()
    confidences = result.boxes.conf.tolist()
    boxes = result.boxes.xyxy.tolist()

    detections = []
    for class_id, confidence, box in zip(class_ids, confidences, boxes):
        x1, y1, x2, y2 = (int(round(value)) for value in box)
        detections.append(
            Detection(
                class_name=result.names[int(class_id)],
                confidence=float(confidence),
                box=(x1, y1, x2, y2),
            )
        )

    detections.sort(key=lambda detection: detection.confidence, reverse=True)

    return detections
