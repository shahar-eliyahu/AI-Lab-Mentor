"""Tests for src/camera.py. cv2.VideoCapture is always mocked: no camera is opened."""

import unittest
from unittest import mock

import numpy as np

from src import camera as camera_module
from src.camera import open_camera, read_frame


def make_frame(height=4, width=6):
    """A small BGR frame whose columns differ, so a flip is visible."""

    frame = np.zeros((height, width, 3), dtype=np.uint8)
    for column in range(width):
        frame[:, column, :] = column * 10
    return frame


class TestOpenCamera(unittest.TestCase):

    def setUp(self):
        patcher = mock.patch.object(camera_module.cv2, "VideoCapture")
        self.video_capture = patcher.start()
        self.addCleanup(patcher.stop)
        self.capture = self.video_capture.return_value

    def test_open_success(self):
        self.capture.isOpened.return_value = True

        result = open_camera(0)

        self.video_capture.assert_called_once_with(0)
        self.assertIs(result, self.capture)
        self.capture.release.assert_not_called()

    def test_uses_given_index(self):
        self.capture.isOpened.return_value = True

        open_camera(2)

        self.video_capture.assert_called_once_with(2)

    def test_open_failure_releases_and_raises(self):
        self.capture.isOpened.return_value = False

        with self.assertRaises(RuntimeError) as context:
            open_camera(3)

        self.capture.release.assert_called_once()
        self.assertIn("3", str(context.exception))


class TestReadFrame(unittest.TestCase):

    def setUp(self):
        self.capture = mock.Mock()

    def test_read_without_flip_returns_frame_unchanged(self):
        frame = make_frame()
        self.capture.read.return_value = (True, frame)

        result = read_frame(self.capture, flip_horizontal=False)

        np.testing.assert_array_equal(result, frame)

    def test_read_with_flip_mirrors_left_and_right(self):
        # cv2.flip is real here; it runs on a small array, not a camera.
        frame = make_frame()
        self.capture.read.return_value = (True, frame)

        result = read_frame(self.capture, flip_horizontal=True)

        np.testing.assert_array_equal(result, frame[:, ::-1, :])
        self.assertEqual(result.shape, frame.shape)
        self.assertEqual(int(result[0, 0, 0]), int(frame[0, -1, 0]))

    def test_flip_twice_restores_original(self):
        frame = make_frame()
        self.capture.read.return_value = (True, frame)
        once = read_frame(self.capture, flip_horizontal=True)

        self.capture.read.return_value = (True, once)
        twice = read_frame(self.capture, flip_horizontal=True)

        np.testing.assert_array_equal(twice, frame)

    def test_failed_read_raises(self):
        self.capture.read.return_value = (False, None)

        with self.assertRaises(RuntimeError):
            read_frame(self.capture, flip_horizontal=False)

    def test_failed_read_does_not_flip(self):
        self.capture.read.return_value = (False, None)

        with mock.patch.object(camera_module.cv2, "flip") as flip:
            with self.assertRaises(RuntimeError):
                read_frame(self.capture, flip_horizontal=True)

        flip.assert_not_called()

    def test_read_does_not_release_camera(self):
        self.capture.read.return_value = (True, make_frame())

        read_frame(self.capture, flip_horizontal=False)

        self.capture.release.assert_not_called()


if __name__ == "__main__":
    unittest.main()
