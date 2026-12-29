"""Tests for main.py (application entry point).

QApplication, the error dialog and the window are mocked: no window is shown.
"""

import unittest
from unittest import mock

import main
from helpers import make_config


class TestMainStartup(unittest.TestCase):

    def setUp(self):
        self.config = make_config()
        self.model = mock.Mock(name="model")
        self.model.names = {i: f"class_{i}" for i in range(61)}
        self.model_record = {
            "model_id": "yolo26n_v1",
            "weights_path": "models/yolo26n_v1.pt",
            "sha256": "07bb6fa04a6ed16640f04c46b90a27431fd2db1f6e5a47aa951eeb390fe6b0d8",
        }

        self.mocks = {}
        targets = {
            "QApplication": {},
            "QMessageBox": {},
            "MainWindow": {},
            "load_config": {"return_value": self.config},
            "load_model": {"return_value": (self.model, self.model_record, 0.422, "cpu")},
        }
        for name, kwargs in targets.items():
            patcher = mock.patch.object(main, name, **kwargs)
            self.mocks[name] = patcher.start()
            self.addCleanup(patcher.stop)

        self.mocks["QApplication"].return_value.exec.return_value = 0

        print_patcher = mock.patch("builtins.print")
        self.print = print_patcher.start()
        self.addCleanup(print_patcher.stop)

    def printed_text(self):
        lines = [" ".join(str(part) for part in call.args) for call in self.print.call_args_list]
        return "\n".join(lines)

    def test_loads_model_once_and_shows_window(self):
        exit_code = main.main()

        self.assertEqual(exit_code, 0)
        self.mocks["load_model"].assert_called_once_with(self.config)
        self.mocks["MainWindow"].assert_called_once()
        self.mocks["MainWindow"].return_value.show.assert_called_once()
        self.mocks["QApplication"].return_value.exec.assert_called_once()

    def test_window_receives_model_and_resolved_settings(self):
        self.config["camera"] = {"index": 2, "flip_horizontal": True}

        main.main()

        model, settings = self.mocks["MainWindow"].call_args.args
        self.assertIs(model, self.model)
        self.assertEqual(settings.model_id, "yolo26n_v1")
        self.assertEqual(settings.confidence, 0.422)
        self.assertEqual(settings.image_size, 640)
        self.assertEqual(settings.device, "cpu")
        self.assertEqual(settings.camera_index, 2)
        self.assertIs(settings.flip_horizontal, True)

    def test_startup_summary_with_auto_confidence(self):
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
        self.mocks["load_model"].return_value = (self.model, self.model_record, 0.5, "cpu")

        main.main()

        self.assertIn("Confidence: 0.5 - manual (configs/detection.yaml)", self.printed_text())

    def test_summary_printed_before_window_is_created(self):
        order = []
        self.print.side_effect = lambda *args: order.append("print")
        self.mocks["MainWindow"].side_effect = lambda *args: order.append("window") or mock.Mock()

        main.main()

        self.assertEqual(order[-1], "window")
        self.assertIn("print", order[:-1])

    def test_startup_failure_shows_dialog_and_no_window(self):
        self.mocks["load_model"].side_effect = ValueError("SHA-256 mismatch")

        exit_code = main.main()

        self.assertEqual(exit_code, 1)
        self.mocks["QMessageBox"].critical.assert_called_once()
        message = self.mocks["QMessageBox"].critical.call_args.args[2]
        self.assertIn("ValueError: SHA-256 mismatch", message)
        self.mocks["MainWindow"].assert_not_called()
        self.mocks["QApplication"].return_value.exec.assert_not_called()

    def test_config_failure_shows_dialog_and_no_model_is_loaded(self):
        self.mocks["load_config"].side_effect = FileNotFoundError("configs/detection.yaml")

        exit_code = main.main()

        self.assertEqual(exit_code, 1)
        self.assertIn("FileNotFoundError", self.mocks["QMessageBox"].critical.call_args.args[2])
        self.mocks["load_model"].assert_not_called()
        self.mocks["MainWindow"].assert_not_called()


if __name__ == "__main__":
    unittest.main()
