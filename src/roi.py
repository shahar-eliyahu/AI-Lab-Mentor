"""Scan Zone (region of interest): normalized rectangle -> pixels, cropping, box mapping.

Conventions used everywhere in this module:
- A rectangle is (x1, y1, x2, y2): x is the column (left to right), y is the row (top to bottom).
- Normalized coordinates are fractions of the frame width (x) and height (y), from 0 to 1.
- Pixel rectangles use exclusive end edges, like NumPy slices: the zone covers columns
  x1 .. x2 - 1 and rows y1 .. y2 - 1, so its size is (x2 - x1) x (y2 - y1).
"""

import numpy as np


def fraction_to_pixel(fraction: float, size: int) -> int:
    """Nearest pixel edge to fraction * size (halves round up)."""

    # int() truncates toward zero, which is rounding down for these non-negative values.
    return int(fraction * size + 0.5)


def scan_zone_to_pixels(
    scan_zone: tuple[float, float, float, float],
    width: int,
    height: int,
) -> tuple[int, int, int, int]:
    """Convert a normalized Scan Zone to pixel edges in a frame of the given size."""

    x1_fraction, y1_fraction, x2_fraction, y2_fraction = scan_zone

    x1 = fraction_to_pixel(x1_fraction, width)
    y1 = fraction_to_pixel(y1_fraction, height)
    x2 = fraction_to_pixel(x2_fraction, width)
    y2 = fraction_to_pixel(y2_fraction, height)

    # A valid normalized zone can still round to zero pixels in a very small frame.
    if x2 <= x1 or y2 <= y1:
        raise ValueError(
            f"Scan zone {scan_zone} is empty in a {width}x{height} frame "
            f"(pixels x {x1}-{x2}, y {y1}-{y2})"
        )

    return x1, y1, x2, y2


def crop_to_zone(frame: np.ndarray, zone: tuple[int, int, int, int]) -> np.ndarray:
    """Return the part of the frame inside the zone (a view: no pixels are copied)."""

    x1, y1, x2, y2 = zone

    # NumPy indexes rows (y) first, then columns (x); the end edges are exclusive.
    return frame[y1:y2, x1:x2]


def boxes_to_frame(boxes: np.ndarray, zone: tuple[int, int, int, int]) -> np.ndarray:
    """Shift boxes from zone coordinates to frame coordinates.

    boxes has one row per box: x1, y1, x2, y2, then any other columns (such as confidence
    and class), which are kept unchanged. A new array is returned.
    """

    offset_x, offset_y = zone[0], zone[1]

    shifted = np.array(boxes, copy=True)
    shifted[:, [0, 2]] += offset_x  # x1 and x2 move right by the zone's left edge
    shifted[:, [1, 3]] += offset_y  # y1 and y2 move down by the zone's top edge

    return shifted
