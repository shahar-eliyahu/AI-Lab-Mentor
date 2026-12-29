"""Tests for src/ui/detection_worker.py.

The worker runs in a real QThread. Camera, warm-up and process_frame are replaced by
fakes that produce numbered frames, so no camera, GPU or trained weights are needed.
Signals are received by a QObject in the main thread, as in the real interface.
"""

import threading
import time
import unittest
from unittest import mock

import numpy as np
from PySide6.QtCore import QObject, Slot

from src.detector import Detection
from src.pipeline import FrameResult
from src.ui import detection_worker
from src.ui.detection_worker import DetectionWorker, FrameUpdate, to_qimage

from helpers import make_settings, qt_app, wait_until


class FakeProcessFrame:
    """Numbered frames: pixel value and detection name carry the same frame number.

    The detection mode is marked in both too: in Scan Zone mode the red channel is 255 and
    the detection name ends with "-zone".
    """

    def __init__(self, fail_after=None, delay_s=0.002):
        self.fail_after = fail_after
        self.delay_s = delay_s
        self.calls = 0
        self.thread_ids = set()
        self.modes = []  # use_scan_zone of every call, in order

    def __call__(self, camera, model, settings, use_scan_zone=False):
        self.calls += 1
        self.modes.append(use_scan_zone)
        self.thread_ids.add(threading.get_ident())

        if self.fail_after is not None and self.calls > self.fail_after:
            raise RuntimeError("Failed to read camera frame.")

        time.sleep(self.delay_s)  # stands in for camera and inference time
        number = self.calls % 256
        frame = np.full((48, 64, 3), number, dtype=np.uint8)
        name = f"frame-{number}"
        if use_scan_zone:
            frame[:, :, 2] = 255  # red channel in BGR order
            name += "-zone"
        detections = [Detection(name, 0.5, (0, 0, 1, 1))]
        return FrameResult(frame, detections, inference_ms=10.0 + number % 2, frame_ms=20.0)


class Receiver(QObject):
    """Collects worker signals in the main thread; optionally acknowledges frames."""

    def __init__(self, worker, acknowledge=True):
        super().__init__()
        self.worker = worker
        self.acknowledge = acknowledge
        self.updates = []
        self.statuses = []
        self.errors = []
        self.finished = False
        worker.frame_ready.connect(self.on_frame)
        worker.status_changed.connect(self.on_status)
        worker.error_occurred.connect(self.on_error)
        worker.finished.connect(self.on_finished)

    @Slot(object)
    def on_frame(self, update):
        self.updates.append(update)
        if self.acknowledge:
            self.worker.frame_displayed()

    @Slot(str)
    def on_status(self, status):
        self.statuses.append(status)

    @Slot(str)
    def on_error(self, message):
        self.errors.append(message)

    @Slot()
    def on_finished(self):
        self.finished = True


class WorkerTestCase(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.app = qt_app()

    def setUp(self):
        self.camera = mock.Mock()
        self.process = FakeProcessFrame()
        self.patch("open_camera", return_value=self.camera)
        self.patch("warm_up_model")
        self.patch("process_frame", side_effect=self.process)

    def patch(self, name, **kwargs):
        patcher = mock.patch.object(detection_worker, name, **kwargs)
        mocked = patcher.start()
        self.addCleanup(patcher.stop)
        setattr(self, name, mocked)
        return mocked

    def make_worker(self, acknowledge=True):
        worker = DetectionWorker(mock.Mock(name="model"), make_settings(camera_index=1))
        receiver = Receiver(worker, acknowledge)
        self.addCleanup(self.stop_worker, worker)
        return worker, receiver

    @staticmethod
    def stop_worker(worker):
        # Never let a running QThread be destroyed at the end of a test.
        worker.request_stop()
        worker.wait(3000)

    def stop_and_finish(self, worker, receiver):
        worker.request_stop()
        self.assertTrue(worker.wait(3000), "worker did not stop")
        self.assertTrue(wait_until(lambda: receiver.finished), "finished signal not received")


class TestWorkerThread(WorkerTestCase):

    def test_runs_in_its_own_thread_and_stops_cleanly(self):
        worker, receiver = self.make_worker()

        worker.start()
        self.assertTrue(wait_until(lambda: len(receiver.updates) >= 5))
        self.stop_and_finish(worker, receiver)

        self.assertNotIn(threading.get_ident(), self.process.thread_ids)
        self.assertEqual(len(self.process.thread_ids), 1)
        self.assertTrue(worker.isFinished())
        self.open_camera.assert_called_once_with(1)
        self.camera.release.assert_called_once()
        self.assertEqual(receiver.statuses, ["Warming up", "Opening camera", "Running"])
        self.assertEqual(receiver.errors, [])

    def test_warm_up_happens_before_camera_opens(self):
        order = []
        self.warm_up_model.side_effect = lambda *args: order.append("warm-up")
        self.open_camera.side_effect = lambda index: order.append("camera") or self.camera
        worker, receiver = self.make_worker()

        worker.start()
        self.assertTrue(wait_until(lambda: len(receiver.updates) >= 1))
        self.stop_and_finish(worker, receiver)

        self.assertEqual(order, ["warm-up", "camera"])
        self.warm_up_model.assert_called_once()

    def test_image_and_detections_are_from_the_same_frame(self):
        worker, receiver = self.make_worker()

        worker.start()
        self.assertTrue(wait_until(lambda: len(receiver.updates) >= 10))
        self.stop_and_finish(worker, receiver)

        for update in receiver.updates:
            self.assertIsInstance(update, FrameUpdate)
            pixel_number = update.image.pixelColor(0, 0).red()
            self.assertEqual(update.detections[0].class_name, f"frame-{pixel_number}")

    def test_metrics_are_sent_with_each_frame(self):
        worker, receiver = self.make_worker()

        worker.start()
        self.assertTrue(wait_until(lambda: len(receiver.updates) >= 5))
        self.stop_and_finish(worker, receiver)

        first, last = receiver.updates[0], receiver.updates[-1]
        self.assertIsNone(first.processing_fps)  # only one frame measured so far
        self.assertGreater(last.processing_fps, 0)
        self.assertTrue(10.0 <= last.inference_ms <= 11.0)
        self.assertAlmostEqual(last.frame_ms, 20.0)

    def test_at_most_one_frame_waits_for_the_interface(self):
        # The receiver never acknowledges: frames keep being processed, but only one is sent.
        worker, receiver = self.make_worker(acknowledge=False)

        worker.start()
        self.assertTrue(wait_until(lambda: self.process.calls >= 30))
        self.stop_and_finish(worker, receiver)

        self.assertEqual(len(receiver.updates), 1)
        self.assertGreaterEqual(self.process.calls, 30)

    def test_acknowledging_allows_the_next_frame(self):
        worker, receiver = self.make_worker(acknowledge=False)

        worker.start()
        self.assertTrue(wait_until(lambda: len(receiver.updates) == 1))
        worker.frame_displayed()
        self.assertTrue(wait_until(lambda: len(receiver.updates) == 2))
        self.stop_and_finish(worker, receiver)

        self.assertEqual(len(receiver.updates), 2)

    def test_stop_requested_before_start(self):
        worker, receiver = self.make_worker()
        worker.request_stop()

        worker.start()
        self.assertTrue(worker.wait(3000))
        self.assertTrue(wait_until(lambda: receiver.finished))

        self.assertEqual(self.process.calls, 0)
        self.camera.release.assert_called_once()
        self.assertEqual(receiver.updates, [])


class TestModeSwitching(WorkerTestCase):
    """Switching between Full Frame and Scan Zone while the real thread is running."""

    @staticmethod
    def update_mode(update):
        """Mode of one update, read separately from its image and from its detections."""

        image_is_zone = update.image.pixelColor(0, 0).red() == 255
        detections_are_zone = update.detections[0].class_name.endswith("-zone")
        return image_is_zone, detections_are_zone

    def test_full_frame_is_the_default(self):
        worker = DetectionWorker(mock.Mock(), make_settings())
        receiver = Receiver(worker)

        worker.start()
        self.assertTrue(wait_until(lambda: len(receiver.updates) >= 3))
        worker.request_stop()
        self.assertTrue(worker.wait(3000))

        self.assertEqual(set(self.process.modes), {False})

    def test_mode_set_before_start_is_used_from_the_first_frame(self):
        worker = DetectionWorker(mock.Mock(), make_settings())
        receiver = Receiver(worker)
        worker.set_scan_zone_enabled(True)

        worker.start()
        self.assertTrue(wait_until(lambda: len(receiver.updates) >= 3))
        worker.request_stop()
        self.assertTrue(worker.wait(3000))

        self.assertEqual(set(self.process.modes), {True})

    def test_switch_while_running_keeps_camera_model_and_frame_consistency(self):
        model = mock.Mock(name="model")
        worker = DetectionWorker(model, make_settings())
        receiver = Receiver(worker)

        worker.start()
        self.assertTrue(wait_until(lambda: len(receiver.updates) >= 5))
        worker.set_scan_zone_enabled(True)
        self.assertTrue(wait_until(lambda: any(self.update_mode(u)[0] for u in receiver.updates)))
        updates_before_switch_back = len(receiver.updates)
        self.assertTrue(wait_until(lambda: len(receiver.updates) >= updates_before_switch_back + 5))
        worker.set_scan_zone_enabled(False)
        self.assertTrue(wait_until(lambda: not self.update_mode(receiver.updates[-1])[0]))
        worker.request_stop()
        self.assertTrue(worker.wait(3000))

        # Each update shows one mode only: the image and the detections always agree.
        modes = []
        for update in receiver.updates:
            image_is_zone, detections_are_zone = self.update_mode(update)
            self.assertEqual(image_is_zone, detections_are_zone)
            modes.append(image_is_zone)

        # Full Frame, then Scan Zone, then Full Frame again: the mode changes exactly twice.
        changes = sum(1 for previous, current in zip(modes, modes[1:]) if previous != current)
        self.assertEqual(changes, 2)

        # The same camera, opened once, and the same model in every call: nothing was reloaded.
        self.open_camera.assert_called_once()
        self.warm_up_model.assert_called_once()
        self.camera.release.assert_called_once()
        for call in self.process_frame.call_args_list:
            self.assertIs(call.args[0], self.camera)
            self.assertIs(call.args[1], model)

    def test_stop_after_switch_releases_camera(self):
        worker = DetectionWorker(mock.Mock(), make_settings())
        receiver = Receiver(worker)

        worker.start()
        self.assertTrue(wait_until(lambda: len(receiver.updates) >= 2))
        worker.set_scan_zone_enabled(True)
        worker.request_stop()

        self.assertTrue(worker.wait(3000))
        self.assertTrue(wait_until(lambda: receiver.finished))
        self.camera.release.assert_called_once()


class TestWorkerErrors(WorkerTestCase):

    def test_camera_open_failure(self):
        self.open_camera.side_effect = RuntimeError("Cannot open camera: 1")
        worker, receiver = self.make_worker()

        worker.start()
        self.assertTrue(worker.wait(3000))
        self.assertTrue(wait_until(lambda: receiver.finished))

        self.assertEqual(receiver.errors, ["RuntimeError: Cannot open camera: 1"])
        self.assertNotIn("Running", receiver.statuses)
        self.assertEqual(self.process.calls, 0)
        self.camera.release.assert_not_called()  # nothing was opened

    def test_read_failure_while_running_releases_camera(self):
        self.process.fail_after = 3
        worker, receiver = self.make_worker()

        worker.start()
        self.assertTrue(worker.wait(3000), "worker should end by itself after the error")
        self.assertTrue(wait_until(lambda: receiver.finished))

        self.assertEqual(len(receiver.errors), 1)
        self.assertIn("Failed to read camera frame.", receiver.errors[0])
        self.camera.release.assert_called_once()

    def test_warm_up_failure_does_not_open_camera(self):
        self.warm_up_model.side_effect = RuntimeError("CUDA out of memory")
        worker, receiver = self.make_worker()

        worker.start()
        self.assertTrue(worker.wait(3000))
        self.assertTrue(wait_until(lambda: receiver.finished))

        self.assertEqual(receiver.errors, ["RuntimeError: CUDA out of memory"])
        self.open_camera.assert_not_called()


class TestToQImage(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.app = qt_app()

    def test_size_and_bgr_channel_order(self):
        frame = np.zeros((30, 40, 3), dtype=np.uint8)
        frame[0, 0] = (255, 0, 0)    # blue in BGR
        frame[0, 1] = (0, 0, 255)    # red in BGR

        image = to_qimage(frame)

        self.assertEqual((image.width(), image.height()), (40, 30))
        self.assertEqual(image.pixelColor(0, 0).getRgb()[:3], (0, 0, 255))
        self.assertEqual(image.pixelColor(1, 0).getRgb()[:3], (255, 0, 0))

    def test_image_owns_its_pixels(self):
        frame = np.zeros((10, 10, 3), dtype=np.uint8)
        image = to_qimage(frame)

        frame[:] = 200  # changing (or freeing) the array must not change the image

        self.assertEqual(image.pixelColor(5, 5).red(), 0)

    def test_non_contiguous_frame(self):
        frame = np.zeros((10, 20, 3), dtype=np.uint8)
        frame[:, :10] = (0, 255, 0)
        mirrored = frame[:, ::-1]  # a view with negative strides

        image = to_qimage(mirrored)

        self.assertEqual(image.pixelColor(0, 0).green(), 0)
        self.assertEqual(image.pixelColor(19, 0).green(), 255)


if __name__ == "__main__":
    unittest.main()
