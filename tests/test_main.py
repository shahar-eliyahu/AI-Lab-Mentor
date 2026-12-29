"""Tests for the video loop in main.py.

Every function main() calls is mocked where main.py imported it: no model is
loaded, no camera is opened and no window is shown.
"""

import unittest
from unittest import mock

import numpy as np

import main
from helpers import make_config

ESC = 27
NO_KEY = 255


class TestMainLoop(unittest.TestCase):

    def setUp(self):
        self.config = make_config()
        self.frame = np.zeros((4, 6, 3), dtype=np.uint8)
        self.camera = mock.Mock()

        model = mock.Mock()
        model.names = {i: f"class_{i}" for i in range(61)}
        self.model_record = {
            "model_id": "yolo26n_v1",
            "weights_path": "models/yolo26n_v1.pt",
            "sha256": "07bb6fa04a6ed16640f04c46b90a27431fd2db1f6e5a47aa951eeb390fe6b0d8",
        }

        self.mocks = {}
        targets = {
            "load_config": {"return_value": self.config},
            "load_model": {"return_value": (model, self.model_record, 0.422, "cpu")},
            "open_camera": {"return_value": self.camera},
            "read_frame": {"return_value": self.frame},
            "create_window": {},
            "show_frame": {"return_value": NO_KEY},
            "is_window_open": {"return_value": True},
            "close_windows": {},
        }
        for name, kwargs in targets.items():
            patcher = mock.patch.object(main, name, **kwargs)
            self.mocks[name] = patcher.start()
            self.addCleanup(patcher.stop)

        print_patcher = mock.patch("builtins.print")
        self.print = print_patcher.start()
        self.addCleanup(print_patcher.stop)

    def printed_text(self):
        lines = [" ".join(str(part) for part in call.args) for call in self.print.call_args_list]
        return "\n".join(lines)

    def assert_resources_released(self):
        self.camera.release.assert_called_once()
        self.mocks["close_windows"].assert_called_once()

    def test_quit_keys(self):
        for key in (ord("q"), ord("Q"), ESC):
            with self.subTest(key=key):
                self.camera.reset_mock()
                self.mocks["close_windows"].reset_mock()
                self.mocks["show_frame"].return_value = key

                main.main()

                self.assert_resources_released()

    def test_other_keys_keep_running_until_quit(self):
        self.mocks["show_frame"].side_effect = [NO_KEY, ord("a"), ord("w"), ord("q")]

        main.main()

        self.assertEqual(self.mocks["show_frame"].call_count, 4)
        self.assert_resources_released()

    def test_window_closed_with_x(self):
        self.mocks["is_window_open"].side_effect = [True, True, False]

        main.main()

        self.assertEqual(self.mocks["show_frame"].call_count, 3)
        self.assert_resources_released()

    def test_quit_key_exits_without_checking_window(self):
        self.mocks["show_frame"].return_value = ESC

        main.main()

        self.mocks["is_window_open"].assert_not_called()

    def test_window_created_once_from_first_frame(self):
        self.mocks["show_frame"].side_effect = [NO_KEY, ord("q")]

        main.main()

        self.mocks["create_window"].assert_called_once_with(self.frame)
        # One read for the window size, then one per loop iteration.
        self.assertEqual(self.mocks["read_frame"].call_count, 3)

    def test_camera_settings_come_from_config(self):
        self.config["camera"] = {"index": 2, "flip_horizontal": True}
        self.mocks["show_frame"].return_value = ord("q")

        main.main()

        self.mocks["open_camera"].assert_called_once_with(2)
        for call in self.mocks["read_frame"].call_args_list:
            self.assertEqual(call.args, (self.camera, True))

    def test_read_failure_in_loop_still_releases(self):
        self.mocks["read_frame"].side_effect = [self.frame, self.frame, RuntimeError("read failed")]

        with self.assertRaises(RuntimeError):
            main.main()

        self.assert_resources_released()

    def test_first_read_failure_still_releases(self):
        self.mocks["read_frame"].side_effect = RuntimeError("read failed")

        with self.assertRaises(RuntimeError):
            main.main()

        self.mocks["create_window"].assert_not_called()
        self.assert_resources_released()

    def test_keyboard_interrupt_still_releases(self):
        self.mocks["show_frame"].side_effect = KeyboardInterrupt

        with self.assertRaises(KeyboardInterrupt):
            main.main()

        self.assert_resources_released()

    def test_camera_open_failure_stops_before_window(self):
        self.mocks["open_camera"].side_effect = RuntimeError("Cannot open camera: 0")

        with self.assertRaises(RuntimeError):
            main.main()

        self.mocks["read_frame"].assert_not_called()
        self.mocks["create_window"].assert_not_called()

    def test_model_failure_stops_before_camera(self):
        self.mocks["load_model"].side_effect = ValueError("SHA-256 mismatch")

        with self.assertRaises(ValueError):
            main.main()

        self.mocks["open_camera"].assert_not_called()

    def test_startup_summary_with_auto_confidence(self):
        # CR-08: model and settings are printed before the camera opens.
        self.mocks["show_frame"].return_value = ord("q")

        main.main()

        text = self.printed_text()
        for expected in (
            "Model: yolo26n_v1",
            "Weights: models/yolo26n_v1.pt",
            "SHA-256: 07bb6fa04a6e (verified)",
            "Confidence: 0.422 - auto (registry val_best_f1_conf)",
            "Image size: 640",
            "Device: cpu",
            "Number of classes: 61",
            "Camera: 0 | flip horizontal: False",
        ):
            with self.subTest(expected=expected):
                self.assertIn(expected, text)
        self.assertNotIn(self.model_record["sha256"], text)

    def test_startup_summary_with_manual_confidence(self):
        self.config["inference"]["confidence"] = 0.5
        model = self.mocks["load_model"].return_value[0]
        self.mocks["load_model"].return_value = (model, self.model_record, 0.5, "cpu")
        self.mocks["show_frame"].return_value = ord("q")

        main.main()

        self.assertIn("Confidence: 0.5 - manual (configs/detection.yaml)", self.printed_text())

    def test_startup_summary_printed_before_camera_opens(self):
        order = []
        self.print.side_effect = lambda *args: order.append("print")
        self.mocks["open_camera"].side_effect = lambda index: order.append("camera") or self.camera
        self.mocks["show_frame"].return_value = ord("q")

        main.main()

        self.assertLess(order.index("print"), order.index("camera"))
        self.assertNotIn("print", order[order.index("camera"):])

    def test_model_is_loaded_but_not_used_in_loop(self):
        # Documents the current stage: YOLO inference is not connected to the loop.
        model = self.mocks["load_model"].return_value[0]
        self.mocks["show_frame"].side_effect = [NO_KEY, ord("q")]

        main.main()

        model.assert_not_called()
        model.predict.assert_not_called()
        model.track.assert_not_called()


if __name__ == "__main__":
    unittest.main()
