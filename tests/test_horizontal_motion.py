"""Measured-stroke and head-threshold contracts for the revised motion rules."""
import math
import unittest

import numpy as np

from motion_detection import MotionConfig, MotionDetector
from test_motion import pose


def measured_path(knots, *, config=None, step_ms=40):
    """Make explicit source observations, including every specified endpoint."""
    detector = MotionDetector(config)
    observations = [knots[0]]
    for previous, current in zip(knots, knots[1:]):
        steps = max(1, math.ceil((current[0] - previous[0]) / step_ms))
        for i in range(1, steps + 1):
            ratio = i / steps
            ms = round(previous[0] + ratio * (current[0] - previous[0]))
            observations.append((ms, previous[1] + ratio * (current[1] - previous[1]),
                                 previous[2] + ratio * (current[2] - previous[2])))
    outputs = [detector._hand("left", np.array([x, y]), ms / 1000)
               for ms, x, y in observations]
    return detector, outputs


class HorizontalStrokeTests(unittest.TestCase):
    def test_five_percent_boundary_and_terminal_leg_count(self):
        _, results = measured_path([(0, 0, 0), (100, .05, 0), (200, 0, 0), (300, .05, 0)])
        state, _, metrics = results[-1]
        self.assertEqual(state, "active")
        self.assertEqual(len(metrics["segments"]), 3)
        self.assertFalse(metrics["segments"][-1]["completed"])
        self.assertEqual(metrics["qualified_other_segments"], 2)

    def test_below_five_percent_is_rejected(self):
        _, results = measured_path([(0, 0, 0), (100, .0499, 0),
                                    (200, 0, 0), (300, .0499, 0)])
        self.assertFalse(any(state == "active" for state, _, _ in results))

    def test_eighty_percent_boundary_is_inclusive(self):
        _, results = measured_path([(0, 0, 0), (100, .1, 0),
                                    (200, .02, 0), (300, .1, 0)])
        self.assertEqual(results[-1][0], "active")
        self.assertAlmostEqual(results[-1][2]["required_segment_span"], .08)

    def test_two_other_segments_must_reach_eighty_percent(self):
        _, results = measured_path([(0, 0, 0), (100, .1, 0),
                                    (200, .021, 0), (300, .1, 0)])
        self.assertNotEqual(results[-1][0], "active")
        self.assertEqual(results[-1][2]["qualified_other_segments"], 0)

    def test_minimum_span_overrides_lower_eighty_percent_value(self):
        _, results = measured_path([(0, 0, 0), (100, .06, 0),
                                    (200, .01, 0), (300, .06, 0)])
        self.assertEqual(results[-1][0], "active")
        self.assertAlmostEqual(results[-1][2]["required_segment_span"], .05)

    def test_maximum_is_excluded_from_two_other_segments(self):
        _, results = measured_path([(0, 0, 0), (100, .1, 0), (200, 0, 0)])
        self.assertNotEqual(results[-1][0], "active")
        self.assertEqual(results[-1][2]["qualified_other_segments"], 1)

    def test_exact_quarter_second_is_rejected(self):
        _, results = measured_path([(0, 0, 0), (250, .1, 0),
                                    (500, 0, 0), (750, .1, 0)])
        self.assertNotEqual(results[-1][0], "active")
        self.assertIsNone(results[-1][2]["maximum_segment_index"])

    def test_just_below_quarter_second_passes(self):
        _, results = measured_path([(0, 0, 0), (249, .1, 0),
                                    (498, 0, 0), (747, .1, 0)])
        self.assertEqual(results[-1][0], "active")

    def test_each_other_segment_also_needs_to_be_fast(self):
        _, results = measured_path([(0, 0, 0), (100, .1, 0),
                                    (350, 0, 0), (450, .1, 0)])
        self.assertNotEqual(results[-1][0], "active")
        self.assertEqual(results[-1][2]["qualified_other_segments"], 1)

    def test_slow_true_maximum_cannot_be_filtered_out(self):
        _, results = measured_path([(0, 0, 0), (300, .2, 0),
                                    (400, .04, 0), (500, .2, 0), (600, .04, 0)])
        self.assertNotEqual(results[-1][0], "active")
        self.assertAlmostEqual(results[-1][2]["maximum_segment_span"], .2)
        self.assertIsNone(results[-1][2]["maximum_segment_index"])

    def test_horizontal_dominance_boundary_is_inclusive(self):
        _, results = measured_path([(0, 0, 0), (100, .15, .1),
                                    (200, 0, 0), (300, .15, .1)])
        self.assertEqual(results[-1][0], "active")

    def test_horizontal_dominance_below_boundary_fails(self):
        _, results = measured_path([(0, 0, 0), (100, .149, .1),
                                    (200, 0, 0), (300, .149, .1)])
        self.assertNotEqual(results[-1][0], "active")
        self.assertEqual(results[-1][1], "motion_not_horizontal")

    def test_legacy_upper_amplitude_and_other_gates_are_inactive(self):
        config = MotionConfig(wave_min_hz=99, wave_min_cycles=99,
                              wave_min_seconds=99, wave_min_samples=999,
                              wave_max_amplitude=.01)
        _, results = measured_path([(0, 0, 0), (100, .4, 0),
                                    (200, 0, 0), (300, .4, 0)], config=config, step_ms=100)
        self.assertEqual(results[-1][0], "active")
        self.assertEqual(results[-1][2]["valid_samples"], 4)
        self.assertLess(results[-1][2]["valid_seconds"], 1.5)

    def test_small_reverse_noise_does_not_split_a_stroke(self):
        _, results = measured_path([(0, 0, 0), (60, .05, 0), (80, .045, 0),
                                    (100, .1, 0), (200, 0, 0), (300, .1, 0)])
        self.assertEqual(results[-1][0], "active")
        self.assertEqual(len(results[-1][2]["segments"]), 3)

    def test_flat_extrema_exclude_stationary_pause_from_following_leg(self):
        _, results = measured_path([(0, 0, 0), (100, .1, 0), (250, .1, 0),
                                    (350, 0, 0), (450, 0, 0), (550, .1, 0)])
        self.assertEqual(results[-1][0], "active")
        segments = results[-1][2]["segments"]
        self.assertEqual(segments[0]["end_seconds"], .1)
        self.assertEqual(segments[1]["start_seconds"], .25)
        self.assertEqual(segments[2]["start_seconds"], .45)
        self.assertTrue(all(abs(segment["duration_seconds"] - .1) < 1e-9
                            for segment in segments))

    def test_old_strokes_expire_from_sliding_window(self):
        detector, results = measured_path([(0, 0, 0), (100, .1, 0),
                                          (200, 0, 0), (300, .1, 0), (2400, .1, 0)])
        self.assertTrue(any(state == "active" for state, _, _ in results))
        self.assertNotEqual(results[-1][0], "active")

    def test_missing_and_source_gap_clear_history(self):
        detector, results = measured_path([(0, 0, 0), (100, .1, 0),
                                          (200, 0, 0), (300, .1, 0)])
        self.assertEqual(results[-1][0], "active")
        self.assertEqual(detector._hand("left", None, .35)[0], "unknown")
        self.assertEqual(detector._hand("left", np.array([0., 0.]), .4)[0], "calibrating")
        self.assertEqual(detector._hand("left", np.array([.1, 0.]), .7)[0], "unknown")

    def test_both_hands_qualify_without_synchronized_strokes(self):
        detector = MotionDetector()
        times = np.array([0, 100, 200, 300, 1000])
        values = np.array([0, .1, 0, .1, .1])
        for ms in range(0, 1001, 25):
            left = float(np.interp(ms, times, values))
            right = float(np.interp(ms - 700, times, values))
            result = detector.update(pose(left=left, right=right), ms, scale=100)
        self.assertEqual(result.wave_state, "both")
        self.assertLessEqual(max(s["end_seconds"] for s in result.metrics["left_segments"]), .3)
        self.assertGreaterEqual(min(s["start_seconds"] for s in result.metrics["right_segments"]), .7)


class RevisedHeadBoundaryTests(unittest.TestCase):
    def test_neutral_requires_half_second(self):
        detector = MotionDetector()
        for ms in range(0, 500, 50):
            result = detector.update(pose(), ms)
            self.assertEqual(result.head_state, "calibrating")
        self.assertEqual(detector.update(pose(), 500).head_state, "normal")

    def test_fifteen_percent_and_fifteen_hundredths_interval(self):
        detector = MotionDetector()
        for ms in range(0, 501, 50):
            detector.update(pose(), ms)
        self.assertEqual(detector.update(pose(nose=.149), 550).turn_count, 0)
        self.assertEqual(detector.update(pose(nose=.15), 600).turn_count, 1)
        self.assertEqual(detector.update(pose(nose=-.15), 740).turn_count, 1)
        self.assertEqual(detector.update(pose(nose=-.15), 750).turn_count, 2)
        self.assertEqual(detector.update(pose(nose=.15), 900).turn_count, 3)
        self.assertTrue(detector.update(pose(nose=-.15), 1050).head_shake)


if __name__ == "__main__":
    unittest.main()
