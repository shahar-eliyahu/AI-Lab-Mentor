"""Tests for src/ui/main_window.py (offscreen; no window appears on screen).

Most tests use a FakeWorker to control the worker's signals exactly. One integration
test runs the real DetectionWorker thread with simulated frames.
"""

import time
import unittest
from unittest import mock

import numpy as np
from PySide6.QtCore import QObject, Signal
from PySide6.QtGui import QImage

from src.detector import Detection
from src.pipeline import FrameResult
from src.ui import detection_worker, main_window
from src.ui.detection_worker import FrameUpdate
from src.ui.main_window import (
    NO_VALUE,
    PANEL_DEFAULT_WIDTH,
    PANEL_MAX_WIDTH,
    PANEL_MIN_WIDTH,
    TABLE_ROW_HEIGHT,
    MainWindow,
    VideoView,
    format_number,
)

from helpers import make_settings, qt_app, wait_until


class FakeWorker(QObject):
    """Stands in for DetectionWorker: same signals and methods, no thread."""

    frame_ready = Signal(object)
    status_changed = Signal(str)
    error_occurred = Signal(str)
    finished = Signal()

    instances = []

    def __init__(self, model, settings, parent=None):
        super().__init__(parent)
        self.model = model
        self.settings = settings
        self.start_calls = 0
        self.stop_calls = 0
        self.displayed_calls = 0
        self.wait_result = True
        self.wait_calls = []
        self.scan_zone_calls = []  # every value passed to set_scan_zone_enabled
        FakeWorker.instances.append(self)

    def start(self):
        self.start_calls += 1

    def request_stop(self):
        self.stop_calls += 1

    def frame_displayed(self):
        self.displayed_calls += 1

    def set_scan_zone_enabled(self, enabled):
        self.scan_zone_calls.append(enabled)

    def wait(self, timeout_ms):
        self.wait_calls.append(timeout_ms)
        return self.wait_result


def make_update(detections=None, size=(48, 64)):
    image = QImage(size[1], size[0], QImage.Format.Format_BGR888)
    image.fill(0)
    return FrameUpdate(
        image=image,
        detections=detections if detections is not None else [],
        inference_ms=21.04,
        frame_ms=33.3,
        processing_fps=29.96,
    )


class WindowTestCase(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.app = qt_app()

    def setUp(self):
        FakeWorker.instances = []
        patcher = mock.patch.object(main_window, "DetectionWorker", FakeWorker)
        patcher.start()
        self.addCleanup(patcher.stop)

        self.model = mock.Mock(name="model")
        self.settings = make_settings(device="cuda:0")
        self.window = MainWindow(self.model, self.settings)
        self.addCleanup(self.window.deleteLater)

    def start(self):
        self.window.start_detection()
        return FakeWorker.instances[-1]


class TestInitialState(WindowTestCase):

    def test_model_information(self):
        self.assertEqual(self.window.model_id_label.text(), "yolo26n_v1")
        self.assertEqual(self.window.device_label.text(), "cuda:0")
        self.assertEqual(self.window.confidence_label.text(), "0.422")
        self.assertEqual(self.window.image_size_label.text(), "640 px")

    def test_buttons_and_status(self):
        self.assertTrue(self.window.start_button.isEnabled())
        self.assertFalse(self.window.stop_button.isEnabled())
        self.assertEqual(self.window.system_status_label.text(), "Idle")
        self.assertEqual(self.window.camera_status_label.text(), "Closed")
        self.assertFalse(self.window.is_running())

    def test_metrics_empty(self):
        for label in (self.window.processing_fps_label, self.window.display_fps_label,
                      self.window.inference_label, self.window.frame_time_label,
                      self.window.detection_count_label):
            self.assertEqual(label.text(), NO_VALUE)
        self.assertEqual(self.window.detections_table.rowCount(), 0)

    def test_window_is_resizable(self):
        self.window.show()
        self.window.resize(900, 600)
        self.app.processEvents()
        self.assertEqual(self.window.size().toTuple(), (900, 600))

        self.window.resize(1600, 1000)
        self.app.processEvents()
        self.assertEqual(self.window.size().toTuple(), (1600, 1000))
        self.window.close()


class TestLayout(WindowTestCase):
    """Splitter, panel width, readability and the video aspect ratio (the window is shown offscreen)."""

    def setUp(self):
        super().setUp()
        self.window.resize(1280, 760)
        self.window.show()
        self.app.processEvents()
        self.addCleanup(self.window.close)

    def panel_width(self):
        return self.window.side_panel.width()

    def drag_panel_to(self, width):
        """Move the splitter handle as a mouse drag does (moveSplitter respects the limits)."""

        splitter = self.window.splitter
        handle_position = splitter.width() - splitter.handleWidth() - width
        splitter.moveSplitter(handle_position, 1)
        self.app.processEvents()

    def test_panel_opens_at_default_width(self):
        self.assertEqual(self.panel_width(), PANEL_DEFAULT_WIDTH)
        self.assertIs(self.window.splitter.widget(0), self.window.video_view)

    def test_panel_width_can_be_changed(self):
        self.drag_panel_to(600)

        self.assertEqual(self.panel_width(), 600)

    def test_panel_width_stays_within_limits(self):
        self.drag_panel_to(100)
        self.assertEqual(self.panel_width(), PANEL_MIN_WIDTH)

        self.drag_panel_to(1100)
        self.assertEqual(self.panel_width(), PANEL_MAX_WIDTH)

    def test_panels_cannot_be_collapsed(self):
        self.assertFalse(self.window.splitter.childrenCollapsible())

    def test_extra_window_width_goes_to_the_video(self):
        video_before = self.window.video_view.width()

        self.window.resize(1700, 760)
        self.app.processEvents()

        self.assertEqual(self.panel_width(), PANEL_DEFAULT_WIDTH)
        self.assertEqual(self.window.video_view.width(), video_before + 420)

    def test_video_keeps_aspect_ratio_when_panel_is_dragged(self):
        image = QImage(640, 480, QImage.Format.Format_BGR888)
        image.fill(0)
        self.window.video_view.set_frame(image)

        for width in (PANEL_MIN_WIDTH, 600, PANEL_MAX_WIDTH):
            with self.subTest(panel_width=width):
                self.drag_panel_to(width)
                pixmap = self.window.video_view.pixmap().size()
                view = self.window.video_view.size()
                self.assertAlmostEqual(pixmap.width() / pixmap.height(), 640 / 480, delta=0.01)
                self.assertTrue(pixmap.width() == view.width() or pixmap.height() == view.height())

    def test_metric_values_are_larger_than_body_text(self):
        body_size = self.window.model_id_label.font().pixelSize()

        for label in (self.window.processing_fps_label, self.window.display_fps_label,
                      self.window.inference_label, self.window.frame_time_label):
            with self.subTest(label=label.objectName()):
                self.assertGreaterEqual(label.font().pixelSize(), body_size + 10)

    def test_detection_table_readability(self):
        table = self.window.detections_table

        self.assertEqual(table.verticalHeader().defaultSectionSize(), TABLE_ROW_HEIGHT)
        self.assertFalse(table.showGrid())

    def test_long_component_name_has_tooltip(self):
        worker = self.start()

        worker.frame_ready.emit(make_update([Detection("Potentiometer-10K-Rotary", 0.8, (0, 0, 1, 1))]))

        self.assertEqual(self.window.detections_table.item(0, 0).toolTip(), "Potentiometer-10K-Rotary")


class TestStartStop(WindowTestCase):

    def test_start_creates_and_starts_one_worker(self):
        worker = self.start()

        self.assertEqual(len(FakeWorker.instances), 1)
        self.assertEqual(worker.start_calls, 1)
        self.assertIs(worker.model, self.model)
        self.assertIs(worker.settings, self.settings)
        self.assertFalse(self.window.start_button.isEnabled())
        self.assertTrue(self.window.stop_button.isEnabled())
        self.assertEqual(self.window.system_status_label.text(), "Starting")

    def test_second_start_is_ignored(self):
        self.start()
        self.window.start_detection()

        self.assertEqual(len(FakeWorker.instances), 1)

    def test_status_follows_the_worker(self):
        worker = self.start()

        worker.status_changed.emit("Warming up")
        self.assertEqual(self.window.system_status_label.text(), "Warming up")
        worker.status_changed.emit("Opening camera")
        self.assertEqual(self.window.camera_status_label.text(), "Opening")
        worker.status_changed.emit("Running")
        self.assertEqual(self.window.system_status_label.text(), "Running")
        self.assertEqual(self.window.camera_status_label.text(), "Open")

    def test_stop_requests_stop_and_waits_for_finish(self):
        worker = self.start()
        worker.status_changed.emit("Running")

        self.window.stop_detection()

        self.assertEqual(worker.stop_calls, 1)
        self.assertEqual(self.window.system_status_label.text(), "Stopping")
        self.assertFalse(self.window.stop_button.isEnabled())
        self.assertFalse(self.window.start_button.isEnabled())  # camera may still be open
        self.assertTrue(self.window.is_running())

        worker.status_changed.emit("Running")  # a late status must not hide "Stopping"
        self.assertEqual(self.window.system_status_label.text(), "Stopping")

        worker.finished.emit()

        self.assertFalse(self.window.is_running())
        self.assertEqual(self.window.system_status_label.text(), "Stopped")
        self.assertEqual(self.window.camera_status_label.text(), "Closed")
        self.assertTrue(self.window.start_button.isEnabled())
        self.assertFalse(self.window.stop_button.isEnabled())

    def test_restart_after_stop_creates_a_new_worker(self):
        first = self.start()
        self.window.stop_detection()
        first.finished.emit()

        second = self.start()

        self.assertIsNot(first, second)
        self.assertEqual(len(FakeWorker.instances), 2)
        self.assertIs(second.model, self.model)  # same model object, loaded once

    def test_stop_without_worker_does_nothing(self):
        self.window.stop_detection()

        self.assertEqual(self.window.system_status_label.text(), "Idle")

    def test_error_is_shown(self):
        worker = self.start()

        worker.error_occurred.emit("RuntimeError: Cannot open camera: 0")
        worker.finished.emit()

        self.assertEqual(self.window.system_status_label.text(), "Error")
        self.assertEqual(self.window.camera_status_label.text(), "Closed")
        self.assertFalse(self.window.error_label.isHidden())
        self.assertIn("Cannot open camera", self.window.error_label.text())
        self.assertTrue(self.window.start_button.isEnabled())

    def test_new_start_clears_previous_error(self):
        worker = self.start()
        worker.error_occurred.emit("RuntimeError: boom")
        worker.finished.emit()

        self.start()

        self.assertTrue(self.window.error_label.isHidden())
        self.assertEqual(self.window.system_status_label.text(), "Starting")


class TestDetectionMode(WindowTestCase):
    """The Full Frame / Scan Zone selector; FakeWorker records what the window sends."""

    def test_selector_offers_both_modes_in_english(self):
        texts = [self.window.mode_selector.itemText(i) for i in range(self.window.mode_selector.count())]

        self.assertEqual(texts, ["Full Frame", "Scan Zone"])

    def test_full_frame_is_selected_by_default(self):
        self.assertEqual(self.window.mode_selector.currentText(), "Full Frame")
        self.assertFalse(self.window.scan_zone_selected())

    def test_start_up_mode_comes_from_the_settings(self):
        window = MainWindow(self.model, make_settings(detection_mode="scan_zone"))
        self.addCleanup(window.deleteLater)

        self.assertEqual(window.mode_selector.currentText(), "Scan Zone")
        self.assertTrue(window.scan_zone_selected())

    def test_start_passes_the_selected_mode_before_the_thread_starts(self):
        self.window.mode_selector.setCurrentText("Scan Zone")

        worker = self.start()

        self.assertEqual(worker.scan_zone_calls, [True])
        self.assertEqual(worker.start_calls, 1)

    def test_switch_while_running_goes_to_the_same_worker(self):
        worker = self.start()

        self.window.mode_selector.setCurrentText("Scan Zone")
        self.window.mode_selector.setCurrentText("Full Frame")

        self.assertEqual(worker.scan_zone_calls, [False, True, False])
        self.assertEqual(len(FakeWorker.instances), 1)  # no new worker: camera and model untouched
        self.assertEqual(worker.start_calls, 1)
        self.assertEqual(worker.stop_calls, 0)
        self.assertTrue(self.window.is_running())

    def test_switch_while_idle_creates_no_worker_and_applies_at_next_start(self):
        self.window.mode_selector.setCurrentText("Scan Zone")

        self.assertEqual(FakeWorker.instances, [])

        worker = self.start()
        self.assertEqual(worker.scan_zone_calls, [True])

    def test_switch_after_worker_finished_is_kept_for_the_next_start(self):
        first = self.start()
        self.window.stop_detection()
        first.finished.emit()

        self.window.mode_selector.setCurrentText("Scan Zone")
        second = self.start()

        self.assertEqual(first.scan_zone_calls, [False])
        self.assertEqual(second.scan_zone_calls, [True])

    def test_selector_stays_enabled_while_running(self):
        self.start()

        self.assertTrue(self.window.mode_selector.isEnabled())


class TestFrameDisplay(WindowTestCase):

    def test_frame_updates_view_metrics_and_table(self):
        worker = self.start()
        detections = [Detection("Resistor", 0.912, (0, 0, 5, 5)), Detection("LED-Light", 0.55, (1, 1, 4, 4))]

        worker.frame_ready.emit(make_update(detections))

        self.assertTrue(self.window.video_view.has_frame())
        self.assertEqual(self.window.processing_fps_label.text(), "30.0")
        self.assertEqual(self.window.inference_label.text(), "21.0 ms")
        self.assertEqual(self.window.frame_time_label.text(), "33.3 ms")
        self.assertEqual(self.window.detection_count_label.text(), "2")
        table = self.window.detections_table
        self.assertEqual(table.rowCount(), 2)
        self.assertEqual(table.item(0, 0).text(), "Resistor")
        self.assertEqual(table.item(0, 1).text(), "0.91")
        self.assertEqual(table.item(1, 0).text(), "LED-Light")
        self.assertEqual(worker.displayed_calls, 1)

    def test_table_shrinks_when_fewer_components(self):
        worker = self.start()
        worker.frame_ready.emit(make_update([Detection("Resistor", 0.9, (0, 0, 1, 1))] * 3))

        worker.frame_ready.emit(make_update([]))

        self.assertEqual(self.window.detections_table.rowCount(), 0)
        self.assertEqual(self.window.detection_count_label.text(), "0")

    def test_display_fps_is_measured_in_the_window(self):
        worker = self.start()

        worker.frame_ready.emit(make_update())
        self.assertEqual(self.window.display_fps_label.text(), NO_VALUE)
        time.sleep(0.02)
        worker.frame_ready.emit(make_update())

        self.assertNotEqual(self.window.display_fps_label.text(), NO_VALUE)
        self.assertEqual(worker.displayed_calls, 2)

    def test_metrics_reset_on_new_start(self):
        worker = self.start()
        worker.frame_ready.emit(make_update([Detection("Resistor", 0.9, (0, 0, 1, 1))]))
        self.window.stop_detection()
        worker.finished.emit()

        self.start()

        self.assertEqual(self.window.processing_fps_label.text(), NO_VALUE)
        self.assertEqual(self.window.detections_table.rowCount(), 0)

    def test_frame_after_worker_finished_is_ignored(self):
        worker = self.start()
        worker.finished.emit()

        worker.frame_ready.emit(make_update([Detection("Resistor", 0.9, (0, 0, 1, 1))]))

        self.assertEqual(self.window.detections_table.rowCount(), 0)
        self.assertEqual(worker.displayed_calls, 0)


class TestClosing(WindowTestCase):

    def test_close_without_worker(self):
        self.window.show()

        self.assertTrue(self.window.close())

    def test_close_while_running_stops_worker(self):
        self.window.show()
        worker = self.start()

        closed = self.window.close()

        self.assertTrue(closed)
        self.assertEqual(worker.stop_calls, 1)
        self.assertEqual(worker.wait_calls, [main_window.STOP_TIMEOUT_MS])

    def test_close_timeout_keeps_running_thread_alive(self):
        self.window.show()
        worker = self.start()
        worker.wait_result = False  # e.g. a camera read that blocks

        closed = self.window.close()

        self.assertFalse(closed)
        self.assertTrue(self.window.isVisible())
        self.assertIs(self.window._worker, worker)  # not deleted while it may still run
        self.assertIn("Waiting for the camera", self.window.error_label.text())

        worker.finished.emit()  # the thread ends later

        self.assertFalse(self.window.isVisible())
        self.assertIsNone(self.window._worker)


class TestHelpers(WindowTestCase):

    def test_format_number(self):
        self.assertEqual(format_number(None), NO_VALUE)
        self.assertEqual(format_number(29.96), "30.0")
        self.assertEqual(format_number(21.04, "ms"), "21.0 ms")
        self.assertEqual(format_number(0.5, decimals=2), "0.50")

    def test_video_view_keeps_aspect_ratio(self):
        view = VideoView()
        view.resize(800, 800)
        view.show()  # resize events reach only a shown widget, as in the real window
        self.addCleanup(view.deleteLater)
        image = QImage(640, 480, QImage.Format.Format_BGR888)
        image.fill(0)

        view.set_frame(image)

        self.assertEqual(view.pixmap().size().toTuple(), (800, 600))

        view.resize(400, 1000)
        self.app.processEvents()
        self.assertEqual(view.pixmap().size().toTuple(), (400, 300))
        view.close()


class TestWindowWithRealWorker(unittest.TestCase):
    """Integration: real DetectionWorker thread with simulated camera frames."""

    @classmethod
    def setUpClass(cls):
        cls.app = qt_app()

    def setUp(self):
        self.camera = mock.Mock()
        self.calls = 0

        self.modes = []

        def fake_process_frame(camera, model, settings, use_scan_zone=False):
            self.calls += 1
            self.modes.append(use_scan_zone)
            time.sleep(0.005)
            frame = np.full((48, 64, 3), 50, dtype=np.uint8)
            detections = [Detection("Resistor", 0.8, (1, 1, 10, 10)), Detection("Buzzer", 0.6, (2, 2, 8, 8))]
            return FrameResult(frame, detections, inference_ms=15.0, frame_ms=25.0)

        self.patched = {}
        for name, kwargs in {
            "open_camera": {"return_value": self.camera},
            "warm_up_model": {},
            "process_frame": {"side_effect": fake_process_frame},
        }.items():
            patcher = mock.patch.object(detection_worker, name, **kwargs)
            self.patched[name] = patcher.start()
            self.addCleanup(patcher.stop)

        self.window = MainWindow(mock.Mock(name="model"), make_settings())
        self.window.show()
        self.addCleanup(self.close_window)

    def close_window(self):
        self.window.close()
        self.window.deleteLater()

    def test_start_run_stop(self):
        self.window.start_button.click()

        self.assertTrue(wait_until(lambda: self.window.detections_table.rowCount() == 2))
        self.assertTrue(wait_until(lambda: self.window.processing_fps_label.text() != NO_VALUE))
        self.assertEqual(self.window.system_status_label.text(), "Running")
        self.assertEqual(self.window.camera_status_label.text(), "Open")
        self.assertEqual(self.window.detections_table.item(0, 0).text(), "Resistor")
        self.assertEqual(self.window.inference_label.text(), "15.0 ms")

        self.window.stop_button.click()

        self.assertTrue(wait_until(lambda: not self.window.is_running()))
        self.assertEqual(self.window.system_status_label.text(), "Stopped")
        self.assertEqual(self.window.camera_status_label.text(), "Closed")
        self.camera.release.assert_called_once()
        self.assertTrue(self.window.start_button.isEnabled())

    def test_close_while_running_releases_camera(self):
        self.window.start_button.click()
        self.assertTrue(wait_until(lambda: self.window.detections_table.rowCount() == 2))

        self.assertTrue(self.window.close())

        self.camera.release.assert_called_once()

    def test_mode_switch_while_running_keeps_the_camera_open(self):
        self.window.start_button.click()
        self.assertTrue(wait_until(lambda: self.window.detections_table.rowCount() == 2))

        self.window.mode_selector.setCurrentText("Scan Zone")
        self.assertTrue(wait_until(lambda: True in self.modes))
        self.window.mode_selector.setCurrentText("Full Frame")
        self.assertTrue(wait_until(lambda: self.modes[-1] is False))

        self.assertEqual(self.window.system_status_label.text(), "Running")
        self.assertEqual(self.window.camera_status_label.text(), "Open")
        self.window.stop_button.click()
        self.assertTrue(wait_until(lambda: not self.window.is_running()))

        self.patched["open_camera"].assert_called_once()
        self.patched["warm_up_model"].assert_called_once()
        self.camera.release.assert_called_once()
        # Full Frame, Scan Zone, Full Frame: the frames follow the switches in order.
        changes = sum(1 for previous, current in zip(self.modes, self.modes[1:]) if previous != current)
        self.assertEqual(changes, 2)


if __name__ == "__main__":
    unittest.main()
