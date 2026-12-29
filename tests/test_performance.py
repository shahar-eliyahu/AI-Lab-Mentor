"""Tests for src/performance.py with a fake clock (deterministic)."""

import unittest

from src.performance import DEFAULT_WINDOW, FpsMeter, RollingAverage


class FakeClock:

    def __init__(self, start=100.0):
        self.now = start

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


class TestFpsMeter(unittest.TestCase):

    def setUp(self):
        self.clock = FakeClock()
        self.meter = FpsMeter(window=5, clock=self.clock)

    def tick_every(self, seconds, count):
        for _ in range(count):
            self.meter.tick()
            self.clock.advance(seconds)

    def test_no_value_before_two_frames(self):
        self.assertIsNone(self.meter.fps())
        self.meter.tick()
        self.assertIsNone(self.meter.fps())

    def test_constant_rate(self):
        self.tick_every(0.040, 5)  # 25 FPS

        self.assertAlmostEqual(self.meter.fps(), 25.0)

    def test_uses_only_the_last_window(self):
        self.tick_every(0.100, 5)   # 10 FPS, then pushed out of the window
        self.tick_every(0.020, 5)   # 50 FPS

        self.assertAlmostEqual(self.meter.fps(), 50.0)

    def test_same_timestamp_gives_no_value(self):
        self.meter.tick()
        self.meter.tick()

        self.assertIsNone(self.meter.fps())

    def test_reset(self):
        self.tick_every(0.040, 5)
        self.meter.reset()

        self.assertIsNone(self.meter.fps())

    def test_default_window_and_clock(self):
        meter = FpsMeter()
        meter.tick()
        meter.tick()

        self.assertEqual(DEFAULT_WINDOW, 30)
        self.assertTrue(meter.fps() is None or meter.fps() > 0)


class TestRollingAverage(unittest.TestCase):

    def test_no_value_before_first(self):
        self.assertIsNone(RollingAverage().mean())

    def test_mean(self):
        average = RollingAverage(window=3)
        for value in (10.0, 20.0, 30.0):
            average.add(value)

        self.assertAlmostEqual(average.mean(), 20.0)

    def test_only_last_window_values(self):
        average = RollingAverage(window=3)
        for value in (1000.0, 10.0, 20.0, 30.0):  # 1000 is an early warm-up spike
            average.add(value)

        self.assertAlmostEqual(average.mean(), 20.0)

    def test_reset(self):
        average = RollingAverage()
        average.add(5.0)
        average.reset()

        self.assertIsNone(average.mean())


if __name__ == "__main__":
    unittest.main()
