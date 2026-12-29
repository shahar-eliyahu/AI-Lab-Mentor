"""Tests for src/detector.py. The YOLO model and its results are fakes."""

import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from src.detector import Detection, detect_components, to_detections


def fake_result(class_ids, confidences, boxes, names=None):
    """An object shaped like ultralytics Results (boxes.cls / conf / xyxy and names)."""

    names = names or {0: "Resistor", 1: "LED-Light", 2: "Buzzer"}
    boxes_object = SimpleNamespace(
        cls=np.array(class_ids, dtype=float),
        conf=np.array(confidences, dtype=float),
        xyxy=np.array(boxes, dtype=float).reshape(-1, 4),
    )
    return SimpleNamespace(boxes=boxes_object, names=names)


class TestDetectComponents(unittest.TestCase):

    def test_predict_arguments(self):
        model = mock.Mock()
        first, second = mock.Mock(), mock.Mock()
        model.predict.return_value = [first, second]
        frame = np.zeros((4, 6, 3), dtype=np.uint8)

        result = detect_components(model, frame, confidence=0.4, image_size=640, device="cuda:0")

        model.predict.assert_called_once_with(
            source=frame, conf=0.4, imgsz=640, device="cuda:0", verbose=False, save=False
        )
        self.assertIs(result, first)

    def test_nothing_is_saved_to_disk(self):
        model = mock.Mock()
        model.predict.return_value = [mock.Mock()]

        detect_components(model, np.zeros((2, 2, 3), dtype=np.uint8), 0.5, 320, "cpu")

        self.assertIs(model.predict.call_args.kwargs["save"], False)


class TestToDetections(unittest.TestCase):

    def test_converts_names_confidence_and_boxes(self):
        result = fake_result([0], [0.876], [[10.4, 20.6, 30.5, 40.49]])

        detections = to_detections(result)

        self.assertEqual(detections, [Detection("Resistor", 0.876, (10, 21, 30, 40))])
        self.assertIsInstance(detections[0].confidence, float)
        self.assertIsInstance(detections[0].box[0], int)

    def test_sorted_by_confidence_highest_first(self):
        result = fake_result(
            [0, 1, 2], [0.5, 0.9, 0.7], [[0, 0, 1, 1], [0, 0, 2, 2], [0, 0, 3, 3]]
        )

        names = [detection.class_name for detection in to_detections(result)]

        self.assertEqual(names, ["LED-Light", "Buzzer", "Resistor"])

    def test_no_detections(self):
        result = fake_result([], [], [])

        self.assertEqual(to_detections(result), [])

    def test_same_class_twice(self):
        result = fake_result([1, 1], [0.6, 0.8], [[0, 0, 1, 1], [5, 5, 6, 6]])

        detections = to_detections(result)

        self.assertEqual([d.class_name for d in detections], ["LED-Light", "LED-Light"])
        self.assertEqual(detections[0].box, (5, 5, 6, 6))

    def test_detection_is_immutable(self):
        detection = Detection("Resistor", 0.9, (0, 0, 1, 1))

        with self.assertRaises(AttributeError):
            detection.confidence = 0.1


if __name__ == "__main__":
    unittest.main()
