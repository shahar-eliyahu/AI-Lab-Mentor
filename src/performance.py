"""Rolling performance measurements, independent of the camera, the model and Qt."""

from collections import deque
from time import perf_counter


DEFAULT_WINDOW = 30  # frames; about one second at 30 FPS


class FpsMeter:
    """Frames per second over the last `window` frames."""

    def __init__(self, window: int = DEFAULT_WINDOW, clock=perf_counter):
        self._timestamps = deque(maxlen=window)
        self._clock = clock

    def tick(self) -> None:
        """Record that one frame was completed now."""

        self._timestamps.append(self._clock())

    def fps(self) -> float | None:
        """Frame rate, or None until two frames were recorded."""

        if len(self._timestamps) < 2:
            return None

        elapsed = self._timestamps[-1] - self._timestamps[0]

        if elapsed <= 0:
            return None

        return (len(self._timestamps) - 1) / elapsed

    def reset(self) -> None:
        self._timestamps.clear()


class RollingAverage:
    """Mean of the last `window` values, for example latencies in milliseconds."""

    def __init__(self, window: int = DEFAULT_WINDOW):
        self._values = deque(maxlen=window)

    def add(self, value: float) -> None:
        self._values.append(value)

    def mean(self) -> float | None:
        """Average, or None before the first value."""

        if not self._values:
            return None

        return sum(self._values) / len(self._values)

    def reset(self) -> None:
        self._values.clear()
