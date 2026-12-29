"""Tests for src/roi.py: normalized zone -> pixels, cropping and box mapping.

Synthetic NumPy arrays only. Many frames below encode each pixel's own position
(column in channel 0, row in channel 1), so a crop can be checked pixel by pixel.
"""

import unittest

import numpy as np

from src.roi import boxes_to_frame, crop_to_zone, fraction_to_pixel, scan_zone_to_pixels

DEFAULT_ZONE = (0.25, 0.2, 0.75, 0.8)  # the default in configs/detection.yaml


def position_frame(width, height):
    """Frame whose pixel at (row y, column x) holds x in channel 0 and y in channel 1."""

    frame = np.zeros((height, width, 3), dtype=np.int32)
    frame[:, :, 0] = np.arange(width)[np.newaxis, :]
    frame[:, :, 1] = np.arange(height)[:, np.newaxis]
    return frame


class TestFractionToPixel(unittest.TestCase):

    def test_exact_values(self):
        self.assertEqual(fraction_to_pixel(0.25, 1280), 320)
        self.assertEqual(fraction_to_pixel(0.2, 720), 144)

    def test_edges_of_the_frame(self):
        self.assertEqual(fraction_to_pixel(0, 1280), 0)
        self.assertEqual(fraction_to_pixel(1, 1280), 1280)
        self.assertEqual(fraction_to_pixel(1.0, 721), 721)

    def test_rounds_to_the_nearest_pixel_edge(self):
        self.assertEqual(fraction_to_pixel(0.3, 101), 30)   # 30.3 -> 30
        self.assertEqual(fraction_to_pixel(0.3, 102), 31)   # 30.6 -> 31

    def test_halves_round_up(self):
        # Python's round() would give 2 and 0 here (round half to even); halves always go up.
        self.assertEqual(fraction_to_pixel(0.5, 5), 3)      # 2.5 -> 3
        self.assertEqual(fraction_to_pixel(0.5, 1), 1)      # 0.5 -> 1

    def test_floating_point_error_does_not_shift_the_edge(self):
        # 0.3 * 1280 is 384.00000000000006 in floating point; 0.7 * 720 is 503.99999999999994.
        self.assertEqual(fraction_to_pixel(0.3, 1280), 384)
        self.assertEqual(fraction_to_pixel(0.7, 720), 504)

    def test_returns_an_int(self):
        self.assertIs(type(fraction_to_pixel(0.25, 1280)), int)


class TestScanZoneToPixels(unittest.TestCase):

    def test_default_zone_in_common_resolutions(self):
        cases = {
            (1280, 720): (320, 144, 960, 576),
            (640, 480): (160, 96, 480, 384),
            (1920, 1080): (480, 216, 1440, 864),
        }
        for (width, height), expected in cases.items():
            with self.subTest(resolution=f"{width}x{height}"):
                self.assertEqual(scan_zone_to_pixels(DEFAULT_ZONE, width, height), expected)

    def test_x_uses_width_and_y_uses_height(self):
        # A zone that is not symmetric shows a swap of x and y at once.
        zone = scan_zone_to_pixels((0.1, 0.5, 0.2, 1.0), width=1000, height=200)

        self.assertEqual(zone, (100, 100, 200, 200))

    def test_whole_frame(self):
        self.assertEqual(scan_zone_to_pixels((0, 0, 1, 1), 1280, 720), (0, 0, 1280, 720))

    def test_odd_resolution_rounding(self):
        # 0.25 * 1279 = 319.75 -> 320; 0.2 * 719 = 143.8 -> 144; 0.75 * 1279 = 959.25 -> 959;
        # 0.8 * 719 = 575.2 -> 575
        self.assertEqual(scan_zone_to_pixels(DEFAULT_ZONE, 1279, 719), (320, 144, 959, 575))

    def test_values_are_ints(self):
        zone = scan_zone_to_pixels(DEFAULT_ZONE, 1279, 719)

        for value in zone:
            self.assertIs(type(value), int)

    def test_zone_that_rounds_to_zero_pixels_is_rejected(self):
        # Valid as fractions (x1 < x2), but 0.40 * 10 and 0.42 * 10 both round to 4.
        with self.assertRaises(ValueError) as context:
            scan_zone_to_pixels((0.40, 0.2, 0.42, 0.8), width=10, height=10)

        message = str(context.exception)
        self.assertIn("empty", message)
        self.assertIn("10x10", message)

    def test_zero_height_after_rounding_is_rejected(self):
        with self.assertRaises(ValueError):
            scan_zone_to_pixels((0.2, 0.5, 0.8, 0.55), width=100, height=4)


class TestCropToZone(unittest.TestCase):

    def test_crop_size_is_end_minus_start(self):
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)

        crop = crop_to_zone(frame, (320, 144, 960, 576))

        self.assertEqual(crop.shape, (432, 640, 3))  # (rows, columns, channels)

    def test_crop_holds_exactly_the_zone_pixels(self):
        frame = position_frame(1280, 720)

        crop = crop_to_zone(frame, (320, 144, 960, 576))

        # First pixel of the crop is frame column 320, row 144.
        self.assertEqual(tuple(crop[0, 0, :2]), (320, 144))
        # Last pixel is column 959, row 575: the end edges are exclusive.
        self.assertEqual(tuple(crop[-1, -1, :2]), (959, 575))

    def test_crop_in_different_resolutions(self):
        for width, height in ((640, 480), (1280, 720), (1920, 1080), (1279, 719)):
            with self.subTest(resolution=f"{width}x{height}"):
                frame = position_frame(width, height)
                zone = scan_zone_to_pixels(DEFAULT_ZONE, width, height)
                x1, y1, x2, y2 = zone

                crop = crop_to_zone(frame, zone)

                self.assertEqual(crop.shape[:2], (y2 - y1, x2 - x1))
                self.assertEqual(tuple(crop[0, 0, :2]), (x1, y1))
                self.assertEqual(tuple(crop[-1, -1, :2]), (x2 - 1, y2 - 1))

    def test_whole_frame_zone_returns_the_whole_frame(self):
        frame = position_frame(64, 48)

        crop = crop_to_zone(frame, (0, 0, 64, 48))

        np.testing.assert_array_equal(crop, frame)

    def test_zone_touching_the_bottom_right_edge(self):
        frame = position_frame(64, 48)

        crop = crop_to_zone(frame, (32, 24, 64, 48))

        self.assertEqual(crop.shape[:2], (24, 32))
        self.assertEqual(tuple(crop[-1, -1, :2]), (63, 47))  # the frame's last pixel

    def test_crop_is_a_view_of_the_frame(self):
        frame = np.zeros((48, 64, 3), dtype=np.uint8)

        crop = crop_to_zone(frame, (10, 5, 20, 15))

        self.assertTrue(np.shares_memory(crop, frame))  # no pixels copied

    def test_grayscale_frame(self):
        frame = np.zeros((48, 64), dtype=np.uint8)

        self.assertEqual(crop_to_zone(frame, (10, 5, 20, 15)).shape, (10, 10))


class TestBoxesToFrame(unittest.TestCase):

    ZONE = (320, 144, 960, 576)

    def test_one_box(self):
        boxes = np.array([[100.0, 50.0, 180.0, 120.0]])

        mapped = boxes_to_frame(boxes, self.ZONE)

        np.testing.assert_array_equal(mapped, [[420.0, 194.0, 500.0, 264.0]])

    def test_x_and_y_get_their_own_offsets(self):
        mapped = boxes_to_frame(np.array([[0.0, 0.0, 0.0, 0.0]]), (7, 3, 50, 50))

        np.testing.assert_array_equal(mapped, [[7.0, 3.0, 7.0, 3.0]])

    def test_box_size_is_unchanged(self):
        boxes = np.array([[100.0, 50.0, 180.0, 120.0]])

        mapped = boxes_to_frame(boxes, self.ZONE)

        self.assertEqual(mapped[0, 2] - mapped[0, 0], 80.0)  # width
        self.assertEqual(mapped[0, 3] - mapped[0, 1], 70.0)  # height

    def test_boxes_at_the_zone_boundaries(self):
        # A box covering the whole 640 x 432 crop maps to the zone's own edges.
        boxes = np.array([[0.0, 0.0, 640.0, 432.0], [639.5, 431.0, 640.0, 432.0]])

        mapped = boxes_to_frame(boxes, self.ZONE)

        np.testing.assert_array_equal(mapped[0], [320.0, 144.0, 960.0, 576.0])
        np.testing.assert_array_equal(mapped[1], [959.5, 575.0, 960.0, 576.0])

    def test_multiple_boxes_with_confidence_and_class(self):
        boxes = np.array([
            [10.0, 20.0, 30.0, 40.0, 0.91, 5.0],
            [0.0, 0.0, 5.0, 5.0, 0.42, 17.0],
        ])

        mapped = boxes_to_frame(boxes, self.ZONE)

        np.testing.assert_array_equal(mapped[:, :4], [[330.0, 164.0, 350.0, 184.0],
                                                      [320.0, 144.0, 325.0, 149.0]])
        np.testing.assert_array_equal(mapped[:, 4:], boxes[:, 4:])  # confidence, class unchanged

    def test_no_boxes(self):
        mapped = boxes_to_frame(np.zeros((0, 6)), self.ZONE)

        self.assertEqual(mapped.shape, (0, 6))

    def test_input_is_not_changed(self):
        boxes = np.array([[1.0, 2.0, 3.0, 4.0]])

        boxes_to_frame(boxes, self.ZONE)

        np.testing.assert_array_equal(boxes, [[1.0, 2.0, 3.0, 4.0]])

    def test_zero_offset_for_a_zone_at_the_origin(self):
        boxes = np.array([[1.0, 2.0, 3.0, 4.0]])

        np.testing.assert_array_equal(boxes_to_frame(boxes, (0, 0, 64, 48)), boxes)


if __name__ == "__main__":
    unittest.main()
