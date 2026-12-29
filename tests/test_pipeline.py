"""Tests for src/pipeline.py: settings, process_frame and warm-up.

Camera, detector and drawing calls are mocked.
"""

import unittest
from unittest import mock

import numpy as np

from src import pipeline
from src.detector import Detection
from src.pipeline import (
    DetectionSettings,
    FrameResult,
    build_settings,
    process_frame,
    warm_up_model,
)

from helpers import make_config, make_settings


class TestBuildSettings(unittest.TestCase):

    def test_settings_from_config_and_resolved_values(self):
        config = make_config()
        config["camera"] = {"index": 3, "flip_horizontal": True}
        config["inference"]["image_size"] = 512

        settings = build_settings(config, {"model_id": "yolo26s_v1"}, 0.361, "cuda:0")

        self.assertEqual(
            settings,
            DetectionSettings("yolo26s_v1", 0.361, 512, "cuda:0", 3, True),
        )

    def test_settings_are_immutable(self):
        settings = make_settings()

        with self.assertRaises(AttributeError):
            settings.confidence = 0.9


class TestProcessFrame(unittest.TestCase):

    def setUp(self):
        self.camera = mock.Mock()
        self.model = mock.Mock()
        self.frame = np.zeros((4, 6, 3), dtype=np.uint8)
        self.annotated = np.ones((4, 6, 3), dtype=np.uint8)
        self.result = mock.Mock()
        self.detections = [Detection("Resistor", 0.9, (0, 0, 2, 2))]

        self.mocks = {}
        targets = {
            "read_frame": {"return_value": self.frame},
            "detect_components": {"return_value": self.result},
            "to_detections": {"return_value": self.detections},
            "draw_detections": {"return_value": self.annotated},
        }
        for name, kwargs in targets.items():
            patcher = mock.patch.object(pipeline, name, **kwargs)
            self.mocks[name] = patcher.start()
            self.addCleanup(patcher.stop)

    def test_returns_annotated_frame_and_detections(self):
        frame_result = process_frame(self.camera, self.model, make_settings())

        self.assertIsInstance(frame_result, FrameResult)
        self.assertIs(frame_result.annotated_frame, self.annotated)
        self.assertEqual(frame_result.detections, self.detections)
        self.mocks["to_detections"].assert_called_once_with(self.result)
        self.mocks["draw_detections"].assert_called_once_with(self.result)

    def test_settings_are_passed_to_camera_and_detector(self):
        settings = make_settings(confidence=0.3, image_size=320, device="cuda:0", flip_horizontal=True)

        process_frame(self.camera, self.model, settings)

        self.mocks["read_frame"].assert_called_once_with(self.camera, True)
        self.mocks["detect_components"].assert_called_once_with(
            model=self.model, frame=self.frame, confidence=0.3, image_size=320, device="cuda:0"
        )

    def test_inference_time_is_separate_from_frame_time(self):
        # Clock: frame start 10.000, inference start 10.010, inference end 10.035, frame end 10.050
        clock = mock.Mock(side_effect=[10.000, 10.010, 10.035, 10.050])

        with mock.patch.object(pipeline, "perf_counter", clock):
            frame_result = process_frame(self.camera, self.model, make_settings())

        self.assertAlmostEqual(frame_result.inference_ms, 25.0)
        self.assertAlmostEqual(frame_result.frame_ms, 50.0)
        self.assertLess(frame_result.inference_ms, frame_result.frame_ms)

    def test_read_failure_propagates_before_detection(self):
        self.mocks["read_frame"].side_effect = RuntimeError("Failed to read camera frame.")

        with self.assertRaises(RuntimeError):
            process_frame(self.camera, self.model, make_settings())

        self.mocks["detect_components"].assert_not_called()

    def test_detection_failure_propagates(self):
        self.mocks["detect_components"].side_effect = RuntimeError("CUDA error")

        with self.assertRaises(RuntimeError):
            process_frame(self.camera, self.model, make_settings())

        self.mocks["draw_detections"].assert_not_called()


class TestWarmUp(unittest.TestCase):

    def test_runs_one_inference_on_blank_image(self):
        model = mock.Mock()
        settings = make_settings(image_size=320, confidence=0.5, device="cpu")

        with mock.patch.object(pipeline, "detect_components") as detect:
            warm_up_model(model, settings)

        detect.assert_called_once()
        args = detect.call_args.args
        self.assertIs(args[0], model)
        self.assertEqual(args[1].shape, (320, 320, 3))
        self.assertEqual(int(args[1].max()), 0)
        self.assertEqual(args[2:], (0.5, 320, "cpu"))


if __name__ == "__main__":
    unittest.main()
