"""Tests for src/visualizer.py."""

import unittest
from unittest import mock

import numpy as np

from src.visualizer import draw_detections


class TestDrawDetections(unittest.TestCase):

    def test_returns_the_plotted_frame(self):
        result = mock.Mock()
        plotted = np.ones((4, 6, 3), dtype=np.uint8)
        result.plot.return_value = plotted

        self.assertIs(draw_detections(result), plotted)
        result.plot.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
