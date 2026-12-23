import math
import unittest

from trace_scale import (
    request_rate_rps,
    scale_timestamps,
    target_rate_rps,
    timestamp_scale_factor,
)


class TraceScaleTests(unittest.TestCase):
    def test_freeinference_window_rate_and_half_capacity_scale(self):
        source_rate = request_rate_rps(11_157, 600)
        self.assertAlmostEqual(source_rate, 18.595)

        target = target_rate_rps(10, 0.5)
        factor = timestamp_scale_factor(source_rate, target)
        self.assertAlmostEqual(target, 5.0)
        self.assertAlmostEqual(factor, 3.719)

        source_end = 600.0
        scaled_end = scale_timestamps([0.0, source_end], origin=0.0, factor=factor)[1]
        replay_rate = 11_157 / scaled_end
        self.assertAlmostEqual(replay_rate, target)

    def test_time_scale_preserves_order_duplicates_and_relative_gaps(self):
        source = [10.0, 10.0, 11.5, 14.0]
        scaled = scale_timestamps(source, origin=10.0, factor=2.5)
        self.assertEqual(scaled, [10.0, 10.0, 13.75, 20.0])
        source_gaps = [b - a for a, b in zip(source, source[1:])]
        scaled_gaps = [b - a for a, b in zip(scaled, scaled[1:])]
        for source_gap, scaled_gap in zip(source_gaps, scaled_gaps):
            self.assertTrue(math.isclose(scaled_gap, source_gap * 2.5))

    def test_validation_rejects_invalid_rates_and_unsorted_times(self):
        for request_count, duration in ((0, 10), (2, 0), (2, float("nan"))):
            with self.subTest(request_count=request_count, duration=duration):
                with self.assertRaises(ValueError):
                    request_rate_rps(request_count, duration)

        for rate, fraction in ((0, 0.5), (10, 0), (10, 1.1)):
            with self.subTest(rate=rate, fraction=fraction):
                with self.assertRaises(ValueError):
                    target_rate_rps(rate, fraction)

        with self.assertRaises(ValueError):
            timestamp_scale_factor(10, 0)
        with self.assertRaises(ValueError):
            scale_timestamps([1.0, 0.0], origin=0.0, factor=2.0)


if __name__ == "__main__":
    unittest.main()
