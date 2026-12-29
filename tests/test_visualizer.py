"""Tests for src/visualizer.py. Every OpenCV GUI call is mocked: no window is shown."""

import unittest
from unittest import mock

import cv2
import numpy as np

from src import visualizer
from src.visualizer import WINDOW_NAME, close_windows, create_window, is_window_open, show_frame


class GuiMockTestCase(unittest.TestCase):

    def patch_cv2(self, name, **kwargs):
        patcher = mock.patch.object(visualizer.cv2, name, **kwargs)
        mocked = patcher.start()
        self.addCleanup(patcher.stop)
        return mocked


class TestShowFrame(GuiMockTestCase):

    def setUp(self):
        self.imshow = self.patch_cv2("imshow")
        self.wait_key = self.patch_cv2("waitKey")
        self.frame = np.zeros((4, 6, 3), dtype=np.uint8)

    def test_shows_frame_in_named_window(self):
        self.wait_key.return_value = -1

        show_frame(self.frame)

        self.imshow.assert_called_once_with(WINDOW_NAME, self.frame)
        self.wait_key.assert_called_once_with(1)

    def test_returns_pressed_key(self):
        for key in (ord("q"), ord("Q"), 27):
            with self.subTest(key=key):
                self.wait_key.return_value = key
                self.assertEqual(show_frame(self.frame), key)

    def test_no_key_is_not_a_quit_key(self):
        self.wait_key.return_value = -1

        key = show_frame(self.frame)

        self.assertEqual(key, 255)
        self.assertNotIn(key, (ord("q"), ord("Q"), 27))

    def test_extended_key_code_is_masked(self):
        self.wait_key.return_value = 0x100000 + ord("q")

        self.assertEqual(show_frame(self.frame), ord("q"))

    def test_custom_delay(self):
        self.wait_key.return_value = -1

        show_frame(self.frame, delay=30)

        self.wait_key.assert_called_once_with(30)


class TestIsWindowOpen(GuiMockTestCase):

    def setUp(self):
        self.get_property = self.patch_cv2("getWindowProperty")

    def test_visible_window(self):
        self.get_property.return_value = 1.0

        self.assertTrue(is_window_open())
        self.get_property.assert_called_once_with(WINDOW_NAME, cv2.WND_PROP_VISIBLE)

    def test_window_closed_with_x(self):
        for value in (0.0, -1.0):
            with self.subTest(value=value):
                self.get_property.return_value = value
                self.assertFalse(is_window_open())

    def test_window_that_no_longer_exists(self):
        self.get_property.side_effect = cv2.error("window not found")

        self.assertFalse(is_window_open())


class TestCreateAndCloseWindows(GuiMockTestCase):

    def test_create_window_uses_frame_size(self):
        named_window = self.patch_cv2("namedWindow")
        resize_window = self.patch_cv2("resizeWindow")
        frame = np.zeros((480, 640, 3), dtype=np.uint8)

        create_window(frame)

        named_window.assert_called_once_with(WINDOW_NAME, cv2.WINDOW_NORMAL)
        resize_window.assert_called_once_with(WINDOW_NAME, 640, 480)

    def test_create_window_with_grayscale_frame(self):
        self.patch_cv2("namedWindow")
        resize_window = self.patch_cv2("resizeWindow")

        create_window(np.zeros((240, 320), dtype=np.uint8))

        resize_window.assert_called_once_with(WINDOW_NAME, 320, 240)

    def test_close_windows(self):
        destroy = self.patch_cv2("destroyAllWindows")

        close_windows()

        destroy.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
