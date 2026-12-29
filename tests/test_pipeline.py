"""Tests for src/pipeline.py: settings, process_frame (Full Frame and Scan Zone) and warm-up.

Camera, detector and drawing calls are mocked, except in TestScanZoneEndToEnd, which uses a
real Ultralytics Results and the real ROI, mapping and drawing code (only the model is fake).
"""

import unittest
from unittest import mock

import numpy as np
from ultralytics.engine.results import Results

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
            DetectionSettings("yolo26s_v1", 0.361, 512, "cuda:0", 3, True, "full_frame", (0.25, 0.2, 0.75, 0.8)),
        )

    def test_detection_settings_from_config(self):
        config = make_config()
        config["detection"] = {"mode": "scan_zone", "scan_zone": {"x1": 0.1, "y1": 0.2, "x2": 0.9, "y2": 0.7}}

        settings = build_settings(config, {"model_id": "yolo26n_v1"}, 0.422, "cpu")

        self.assertEqual(settings.detection_mode, "scan_zone")
        self.assertEqual(settings.scan_zone, (0.1, 0.2, 0.9, 0.7))  # x1, y1, x2, y2 order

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

    def test_full_frame_is_the_default_and_does_not_crop(self):
        with mock.patch.object(pipeline, "result_in_frame") as move, \
                mock.patch.object(pipeline, "draw_scan_zone") as draw_zone:
            process_frame(self.camera, self.model, make_settings())
            process_frame(self.camera, self.model, make_settings(), use_scan_zone=False)

        for call in self.mocks["detect_components"].call_args_list:
            self.assertIs(call.kwargs["frame"], self.frame)  # the whole frame, not a crop
        move.assert_not_called()
        draw_zone.assert_not_called()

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


class TestProcessFrameScanZone(unittest.TestCase):
    """Scan Zone mode: the calls and their order, with every step mocked."""

    def setUp(self):
        self.camera = mock.Mock()
        self.model = mock.Mock()
        self.frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        self.frame[144:576, 320:960] = 255  # the default zone is white, the rest black
        self.crop_result = mock.Mock(name="crop_result")
        self.frame_result = mock.Mock(name="frame_result")
        self.boxes_drawn = np.ones((720, 1280, 3), dtype=np.uint8)
        self.zone_drawn = np.full((720, 1280, 3), 2, dtype=np.uint8)
        self.detections = [Detection("Resistor", 0.9, (420, 194, 500, 264))]

        self.mocks = {}
        targets = {
            "read_frame": {"return_value": self.frame},
            "detect_components": {"return_value": self.crop_result},
            "result_in_frame": {"return_value": self.frame_result},
            "to_detections": {"return_value": self.detections},
            "draw_detections": {"return_value": self.boxes_drawn},
            "draw_scan_zone": {"return_value": self.zone_drawn},
        }
        for name, kwargs in targets.items():
            patcher = mock.patch.object(pipeline, name, **kwargs)
            self.mocks[name] = patcher.start()
            self.addCleanup(patcher.stop)

    def run_scan_zone(self, settings=None):
        return process_frame(self.camera, self.model, settings or make_settings(), use_scan_zone=True)

    def test_only_the_cropped_zone_is_passed_to_the_detector(self):
        self.run_scan_zone()

        model_input = self.mocks["detect_components"].call_args.kwargs["frame"]
        self.assertEqual(model_input.shape, (432, 640, 3))  # 960 - 320 by 576 - 144
        self.assertTrue((model_input == 255).all())         # exactly the white zone

    def test_confidence_image_size_and_device_are_unchanged(self):
        settings = make_settings(confidence=0.3, image_size=320, device="cuda:0")

        self.run_scan_zone(settings)

        kwargs = self.mocks["detect_components"].call_args.kwargs
        self.assertIs(kwargs["model"], self.model)
        self.assertEqual((kwargs["confidence"], kwargs["image_size"], kwargs["device"]), (0.3, 320, "cuda:0"))

    def test_boxes_are_mapped_before_detections_and_drawing(self):
        frame_result = self.run_scan_zone()

        self.mocks["result_in_frame"].assert_called_once_with(self.crop_result, self.frame, (320, 144, 960, 576))
        # The table and the drawing both use the mapped result, never the crop result.
        self.mocks["to_detections"].assert_called_once_with(self.frame_result)
        self.mocks["draw_detections"].assert_called_once_with(self.frame_result)
        self.mocks["draw_scan_zone"].assert_called_once_with(self.boxes_drawn, (320, 144, 960, 576))
        self.assertIs(frame_result.annotated_frame, self.zone_drawn)
        self.assertEqual(frame_result.detections, self.detections)

    def test_zone_follows_the_camera_resolution(self):
        self.mocks["read_frame"].return_value = np.zeros((480, 640, 3), dtype=np.uint8)

        self.run_scan_zone()

        self.assertEqual(self.mocks["detect_components"].call_args.kwargs["frame"].shape, (288, 320, 3))
        self.assertEqual(self.mocks["result_in_frame"].call_args.args[2], (160, 96, 480, 384))

    def test_custom_zone_from_settings(self):
        self.run_scan_zone(make_settings(scan_zone=(0.0, 0.5, 0.5, 1.0)))

        self.assertEqual(self.mocks["detect_components"].call_args.kwargs["frame"].shape, (360, 640, 3))

    def test_inference_time_measures_the_detector_only(self):
        clock = mock.Mock(side_effect=[1.000, 1.002, 1.016, 1.030])

        with mock.patch.object(pipeline, "perf_counter", clock):
            frame_result = self.run_scan_zone()

        self.assertAlmostEqual(frame_result.inference_ms, 14.0)
        self.assertAlmostEqual(frame_result.frame_ms, 30.0)


class TestScanZoneEndToEnd(unittest.TestCase):
    """Real ROI, mapping, conversion and drawing; the model is a fake that 'detects' in its input."""

    def setUp(self):
        self.frame = np.full((720, 1280, 3), 90, dtype=np.uint8)
        self.camera = mock.Mock()
        self.model_inputs = []

        def fake_detect(model, frame, confidence, image_size, device):
            # One box at (100, 50)-(180, 120) in the coordinates of whatever image it is given,
            # as Ultralytics returns them after undoing its letterbox.
            self.model_inputs.append(frame)
            boxes = np.array([[100.0, 50.0, 180.0, 120.0, 0.87, 0.0]], dtype=np.float32)
            return Results(orig_img=frame, path="camera", names={0: "Resistor"}, boxes=boxes)

        for name, kwargs in {"read_frame": {"return_value": self.frame},
                             "detect_components": {"side_effect": fake_detect}}.items():
            patcher = mock.patch.object(pipeline, name, **kwargs)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_scan_zone_box_is_shown_at_its_place_in_the_full_frame(self):
        frame_result = process_frame(self.camera, mock.Mock(), make_settings(), use_scan_zone=True)

        self.assertEqual(self.model_inputs[0].shape, (432, 640, 3))
        self.assertEqual(frame_result.detections[0].box, (420, 194, 500, 264))  # 100 + 320, 50 + 144
        self.assertEqual(frame_result.annotated_frame.shape, (720, 1280, 3))
        self.assertEqual(int(frame_result.annotated_frame[10, 10, 0]), 45)      # outside: 90 -> 45
        self.assertGreater(int(np.abs(frame_result.annotated_frame[194, 420:500].astype(int) - 90).max()), 0)

    def test_full_frame_box_is_not_shifted(self):
        frame_result = process_frame(self.camera, mock.Mock(), make_settings(), use_scan_zone=False)

        self.assertIs(self.model_inputs[0], self.frame)
        self.assertEqual(frame_result.detections[0].box, (100, 50, 180, 120))
        self.assertEqual(int(frame_result.annotated_frame[10, 700, 0]), 90)     # nothing darkened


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
