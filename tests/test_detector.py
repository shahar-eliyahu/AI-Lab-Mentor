"""Tests for src/detector.py. The YOLO model and its results are fakes."""

import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from ultralytics.engine.results import Results

from src.detector import Detection, detect_components, result_in_frame, to_detections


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


class TestResultInFrame(unittest.TestCase):
    """A real Ultralytics Results built from arrays (no model): crop result -> full-frame result."""

    NAMES = {0: "Resistor", 1: "LED-Light"}
    ZONE = (320, 144, 960, 576)  # default zone in a 1280 x 720 frame

    def setUp(self):
        self.frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        self.crop = self.frame[144:576, 320:960]

    def crop_result(self, rows):
        boxes = np.array(rows, dtype=np.float32).reshape(-1, 6)
        return Results(orig_img=self.crop, path="camera", names=self.NAMES, boxes=boxes)

    def test_boxes_are_moved_to_frame_coordinates(self):
        result = self.crop_result([[100, 50, 180, 120, 0.9, 0]])

        moved = result_in_frame(result, self.frame, self.ZONE)

        np.testing.assert_allclose(moved.boxes.xyxy, [[420, 194, 500, 264]])

    def test_torch_boxes_as_returned_by_predict(self):
        import torch
        boxes = torch.tensor([[100.0, 50.0, 180.0, 120.0, 0.9, 0.0]])
        result = Results(orig_img=self.crop, path="camera", names=self.NAMES, boxes=boxes)

        moved = result_in_frame(result, self.frame, self.ZONE)

        np.testing.assert_allclose(moved.boxes.xyxy, [[420, 194, 500, 264]])

    def test_confidence_class_and_names_are_kept(self):
        result = self.crop_result([[10, 20, 30, 40, 0.91, 1], [0, 0, 5, 5, 0.45, 0]])

        moved = result_in_frame(result, self.frame, self.ZONE)

        np.testing.assert_allclose(moved.boxes.conf, [0.91, 0.45], rtol=1e-6)
        np.testing.assert_array_equal(moved.boxes.cls, [1, 0])
        self.assertEqual(moved.names, self.NAMES)

    def test_new_result_refers_to_the_whole_frame(self):
        moved = result_in_frame(self.crop_result([[1, 1, 2, 2, 0.5, 0]]), self.frame, self.ZONE)

        self.assertIs(moved.orig_img, self.frame)
        self.assertEqual(moved.orig_shape, (720, 1280))

    def test_original_crop_result_is_not_changed(self):
        result = self.crop_result([[100, 50, 180, 120, 0.9, 0]])

        result_in_frame(result, self.frame, self.ZONE)

        np.testing.assert_allclose(result.boxes.xyxy, [[100, 50, 180, 120]])

    def test_no_detections(self):
        moved = result_in_frame(self.crop_result([]), self.frame, self.ZONE)

        self.assertEqual(len(moved.boxes), 0)
        self.assertEqual(to_detections(moved), [])

    def test_detections_and_drawing_use_frame_coordinates(self):
        result = self.crop_result([[100, 50, 180, 120, 0.9, 0], [600, 400, 640, 432, 0.6, 1]])

        moved = result_in_frame(result, self.frame, self.ZONE)
        detections = to_detections(moved)
        drawn = moved.plot()

        self.assertEqual(detections[0], Detection("Resistor", 0.8999999761581421, (420, 194, 500, 264)))
        self.assertEqual(detections[1].box, (920, 544, 960, 576))  # box touching the zone corner
        self.assertEqual(drawn.shape, (720, 1280, 3))              # drawn on the full frame
        self.assertGreater(int(drawn[194, 420:500].max()), 0)      # box line at the mapped place


if __name__ == "__main__":
    unittest.main()
