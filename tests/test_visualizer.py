"""Tests for src/visualizer.py."""

import unittest
from unittest import mock

import numpy as np

from src.visualizer import SCAN_ZONE_COLOR, draw_detections, draw_scan_zone


class TestDrawDetections(unittest.TestCase):

    def test_returns_the_plotted_frame(self):
        result = mock.Mock()
        plotted = np.ones((4, 6, 3), dtype=np.uint8)
        result.plot.return_value = plotted

        self.assertIs(draw_detections(result), plotted)
        result.plot.assert_called_once_with()


class TestDrawScanZone(unittest.TestCase):

    ZONE = (16, 12, 48, 36)  # in a 64 x 48 frame

    def setUp(self):
        self.frame = np.full((48, 64, 3), 200, dtype=np.uint8)

    def test_outside_is_darkened_and_inside_is_unchanged(self):
        output = draw_scan_zone(self.frame, self.ZONE)

        self.assertEqual(tuple(output[0, 0]), (100, 100, 100))      # top-left corner of the frame
        self.assertEqual(tuple(output[47, 63]), (100, 100, 100))    # bottom-right corner
        self.assertEqual(tuple(output[24, 32]), (200, 200, 200))    # centre of the zone

    def test_border_is_drawn_on_the_zone_edges(self):
        output = draw_scan_zone(self.frame, self.ZONE)

        self.assertEqual(tuple(output[12, 30]), SCAN_ZONE_COLOR)    # top edge
        self.assertEqual(tuple(output[35, 30]), SCAN_ZONE_COLOR)    # bottom edge: last row y2 - 1
        self.assertEqual(tuple(output[24, 16]), SCAN_ZONE_COLOR)    # left edge
        self.assertEqual(tuple(output[24, 47]), SCAN_ZONE_COLOR)    # right edge: last column x2 - 1

    def test_returns_a_new_image_of_the_same_size(self):
        output = draw_scan_zone(self.frame, self.ZONE)

        self.assertEqual(output.shape, self.frame.shape)
        self.assertEqual(output.dtype, np.uint8)
        self.assertFalse(np.shares_memory(output, self.frame))
        self.assertTrue((self.frame == 200).all())                  # input unchanged

    def test_zone_covering_the_whole_frame_darkens_nothing(self):
        output = draw_scan_zone(self.frame, (0, 0, 64, 48))

        self.assertEqual(tuple(output[24, 32]), (200, 200, 200))
        self.assertFalse((output == 100).all(axis=2).any())


if __name__ == "__main__":
    unittest.main()
