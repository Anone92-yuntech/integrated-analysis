"""Five-second IoU watch with independent full ten-second real-box history."""
import unittest

import numpy as np

from seat_detection import SeatConfig, SeatDetector
from target_selection import TrackObservation
from test_seat_integrated import pose


# Width 510 gives exact inclusive IoU endpoints for shifts170=.5,90=.7.
ROI = (500., 100., 1010., 400.)
SHAPE = (800, 1800, 3)


def observation(dx=120, *, track_id=1, observed=True, box=None):
    bounds = np.asarray(ROI)+[dx, 0, dx, 0] if box is None else np.asarray(box, dtype=float)
    return TrackObservation(track_id, bounds, observed, 100, 0, 0)


def return_pose(dx=120):
    result = pose()
    result.points[:, 0] += 605+dx
    return result


def frozen(**changes):
    return SeatDetector(SeatConfig(**changes), roi=ROI)


def feed(seat, start, end, *, dx=120, key=None, track_id=1, has_pose=False):
    result = None
    for ms in range(start, end+1, 100):
        result = seat.update(return_pose(dx) if has_pose else None,
                             observation(dx, track_id=track_id), ms,
                             frame_shape=SHAPE, identity_key=key)
    return result


class SeatUpdateHistoryTests(unittest.TestCase):
    def test_defaults_allow_average_longer_than_band_watch(self):
        config = SeatConfig()
        self.assertEqual((config.reselect_seconds, config.reselect_average_seconds), (5, 10))
        self.assertEqual((config.reselect_iou_min, config.reselect_iou_max), (.5, .7))
        self.assertEqual(SeatConfig(reselect_average_seconds=15).reselect_average_seconds, 15)
        invalid = ({'reselect_iou_min': 0}, {'reselect_iou_max': 1.01},
                   {'reselect_iou_min': .7}, {'reselect_iou_max': .5},
                   {'reselect_iou_min': np.nan}, {'reselect_iou_max': np.inf},
                   {'reselect_iou_min': True}, {'reselect_seconds': 0},
                   {'reselect_seconds': -1}, {'reselect_seconds': np.inf},
                   {'reselect_average_seconds': 0}, {'reselect_average_seconds': np.nan},
                   {'reselect_average_seconds': True})
        for changes in invalid:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                SeatConfig(**changes)

    def test_five_second_band_waits_until_full_ten_second_history(self):
        seat = frozen()
        at_five = feed(seat, 0, 5000)
        self.assertEqual(at_five.reselect_band_seconds, 5)
        self.assertEqual(at_five.reselect_history_seconds, 5)
        self.assertEqual(at_five.reselection_count, 0)
        almost = feed(seat, 5100, 9900)
        self.assertEqual(almost.reselection_count, 0)
        self.assertAlmostEqual(almost.reselect_history_seconds, 9.9)
        done = seat.update(None, observation(), 10000, frame_shape=SHAPE)
        self.assertEqual(done.reselection_count, 1)
        self.assertEqual(done.reselect_band_seconds, 10)
        self.assertEqual(done.reselect_history_seconds, 10)
        self.assertEqual(done.reselect_sample_count, 100)
        self.assertEqual(done.last_reselection_time_seconds, 10)
        self.assertEqual(done.last_reselection_sample_count, 100)
        np.testing.assert_allclose(done.seat_roi, np.asarray(ROI)+[120, 0, 120, 0])

    def test_history_before_band_allows_update_at_exactly_five_band_seconds(self):
        seat = frozen()
        feed(seat, 0, 5000, dx=0)
        feed(seat, 5100, 10000)
        almost = seat.update(None, observation(), 10099, frame_shape=SHAPE)
        self.assertEqual(almost.reselection_count, 0)
        self.assertAlmostEqual(almost.reselect_band_seconds, 4.999)
        done = seat.update(None, observation(), 10100, frame_shape=SHAPE)
        self.assertEqual(done.reselection_count, 1)
        self.assertEqual(done.reselect_band_seconds, 5)
        event = done.reselection_event
        self.assertEqual(event['average_start_exclusive_seconds'], .1)
        self.assertEqual(event['average_end_inclusive_seconds'], 10.1)
        # Samples at0/.1 are excluded. 49 prior zero shifts and52 band samples.
        expected_shift = 52*120/101
        np.testing.assert_allclose(done.seat_roi, np.asarray(ROI)+[expected_shift, 0, expected_shift, 0])

    def test_band_endpoints_are_inclusive(self):
        for dx, expected_iou in ((170, .5), (90, .7)):
            with self.subTest(dx=dx):
                seat = frozen()
                feed(seat, 0, 5000, dx=0)
                feed(seat, 5100, 10000, dx=dx)
                done = seat.update(None, observation(dx), 10100, frame_shape=SHAPE)
                self.assertEqual(done.reselection_count, 1)
                self.assertEqual(done.reselection_event['previous_iou'], expected_iou)

    def test_left_endpoint_excluded_current_frame_included_four_corner_mean(self):
        seat = frozen(reselect_seconds=15)
        eligible = []
        for index, ms in enumerate(range(0, 15001, 100)):
            box = np.array([620+index%3, 90+index%2, 1130+index%5, 410+index%7], dtype=float)
            if ms > 5000:
                eligible.append(box.copy())
            result = seat.update(None, observation(box=box), ms, frame_shape=SHAPE)
        np.testing.assert_allclose(result.seat_roi, np.mean(eligible, axis=0), atol=1e-10)
        event = result.reselection_event
        self.assertEqual(event['sample_count'], 100)
        self.assertEqual(event['average_start_exclusive_seconds'], 5)
        self.assertEqual(event['average_end_inclusive_seconds'], 15)
        self.assertEqual(event['previous_roi'], list(ROI))
        np.testing.assert_allclose(event['new_roi'], result.seat_roi)

    def test_out_of_band_resets_watch_without_erasing_valid_box_history(self):
        seat = frozen()
        feed(seat, 0, 5000)
        outside = seat.update(None, observation(0), 5100, frame_shape=SHAPE)
        self.assertEqual(outside.reselect_band_seconds, 0)
        self.assertEqual(outside.reselect_history_seconds, 5.1)
        self.assertEqual(outside.reselect_sample_count, 52)
        self.assertEqual(feed(seat, 5200, 10100).reselection_count, 0)
        done = seat.update(None, observation(), 10200, frame_shape=SHAPE)
        self.assertEqual(done.reselect_band_seconds, 5)
        self.assertEqual(done.reselection_count, 1)

    def test_missing_prediction_invalid_and_outside_clear_history_and_watch(self):
        failures = ((None, SHAPE), (observation(observed=False), SHAPE),
                    (observation(box=(500, 100, np.nan, 400)), SHAPE),
                    (observation(box=(500, 100, 500, 400)), SHAPE),
                    (observation(2000), SHAPE), (observation(), (0, 1800)))
        for unavailable, shape in failures:
            with self.subTest(unavailable=unavailable):
                seat = frozen()
                feed(seat, 0, 5000)
                lost = seat.update(None, unavailable, 5100, frame_shape=shape)
                self.assertEqual(lost.state, 'unknown')
                self.assertEqual(lost.reselect_band_seconds, 0)
                self.assertEqual(lost.reselect_sample_count, 0)
                self.assertEqual(lost.reselect_history_seconds, 0)
                self.assertEqual(feed(seat, 5200, 15100).reselection_count, 0)
                done = seat.update(None, observation(), 15200, frame_shape=SHAPE)
                self.assertEqual(done.reselection_count, 1)

    def test_source_gap_restarts_ten_second_history(self):
        seat = frozen()
        feed(seat, 0, 5000)
        restarted = seat.update(None, observation(), 6000, frame_shape=SHAPE)
        self.assertEqual(restarted.reselect_history_seconds, 0)
        self.assertEqual(restarted.reselect_band_seconds, 0)
        self.assertEqual(restarted.reselect_sample_count, 1)
        self.assertEqual(feed(seat, 6100, 15900).reselection_count, 0)
        self.assertEqual(seat.update(None, observation(), 16000).reselection_count, 1)

    def test_exact_maximum_gap_keeps_history(self):
        seat = frozen()
        feed(seat, 0, 5000)
        result = seat.update(None, observation(), 5250)
        self.assertEqual(result.reselect_history_seconds, 5.25)
        self.assertEqual(result.reselect_band_seconds, 5.25)

    def test_minimum_sample_requirement_must_also_be_met(self):
        seat = frozen(max_gap_seconds=3)
        for ms in range(0, 10001, 2000):
            result = seat.update(None, observation(), ms)
        self.assertEqual(result.reselect_history_seconds, 10)
        self.assertEqual(result.reselect_sample_count, 5)
        self.assertEqual(result.reselection_count, 0)
        for ms in range(10100, 10501, 100):
            result = seat.update(None, observation(), ms)
        self.assertEqual(result.reselection_count, 1)
        self.assertEqual(result.reselection_event['sample_count'], 10)

    def test_initial_stable_collection_seeds_independent_history(self):
        seat = SeatDetector()
        ready = feed(seat, 0, 10000, dx=0)
        self.assertEqual(ready.reference_source, 'automatic')
        self.assertEqual(ready.reselect_history_seconds, 10)
        self.assertEqual(ready.reselect_band_seconds, 0)
        self.assertEqual(ready.reselection_count, 0)
        self.assertEqual(feed(seat, 10100, 15000).reselection_count, 0)
        updated = seat.update(None, observation(), 15100)
        self.assertEqual(updated.reselection_count, 1)
        self.assertEqual(updated.reselection_event['band_seconds'], 5)

    def test_no_initial_displacement_gate_is_applied_to_updates(self):
        seat = frozen(max_displacement_ratio=.001)
        eligible = []
        for index, ms in enumerate(range(0, 10001, 100)):
            dx = -120 if index%4 == 0 else 120
            if ms > 0:
                eligible.append(observation(dx).bbox)
            result = seat.update(None, observation(dx), ms)
        self.assertEqual(result.reselection_count, 1)
        np.testing.assert_allclose(result.seat_roi, np.mean(eligible, axis=0))

    def test_toy_and_pose_diagnostics_do_not_block_before_any_departure(self):
        seat = frozen()
        for index, ms in enumerate(range(0, 10001, 100)):
            result = seat.update(None, observation(), ms,
                toy_trigger=(True, False, None)[index%3], mediapipe_detected=bool(index%2))
        self.assertEqual(result.reselection_count, 1)

    def test_confirmed_departure_requires_trusted_return_before_band_watch(self):
        seat = frozen()
        self.assertEqual(feed(seat, 0, 2000, dx=400).state, 'away')
        blocked = feed(seat, 2100, 13000, dx=120)
        self.assertEqual(blocked.state, 'seated')
        self.assertTrue(blocked.return_required)
        self.assertEqual(blocked.reselect_band_seconds, 0)
        self.assertEqual(blocked.reselection_count, 0)
        returned = seat.update(return_pose(), observation(), 13100)
        self.assertFalse(returned.return_required)
        self.assertEqual(returned.reselect_band_seconds, 0)
        self.assertEqual(feed(seat, 13200, 18000).reselection_count, 0)
        done = seat.update(None, observation(), 18100)
        self.assertEqual(done.reselection_count, 1)
        self.assertEqual(done.reselection_event['band_seconds'], 5)

    def test_low_confidence_return_pose_cannot_unlock_update(self):
        seat = frozen()
        feed(seat, 0, 2000, dx=400)
        weak = return_pose()
        weak.presence[11] = .69
        for ms in range(2100, 13001, 100):
            result = seat.update(weak, observation(), ms)
        self.assertTrue(result.return_required)
        self.assertEqual(result.reselection_count, 0)

    def test_identity_or_generation_change_resets_history_preserves_reference(self):
        for key, identifier in (((1, 2), 2), ((2, 1), 1)):
            with self.subTest(key=key):
                seat = frozen()
                feed(seat, 0, 5000, key=(1, 1))
                changed = seat.update(None, observation(track_id=identifier), 5100, identity_key=key)
                self.assertEqual(changed.reselect_history_seconds, 0)
                self.assertEqual(changed.reselect_sample_count, 1)
                self.assertEqual(changed.seat_roi, ROI)
                self.assertEqual(feed(seat, 5200, 15000, key=key, track_id=identifier).reselection_count, 0)
                done = seat.update(None, observation(track_id=identifier), 15100, identity_key=key)
                self.assertEqual(done.reselection_count, 1)

    def test_r_keeps_completed_diagnostics_but_clears_new_history(self):
        seat = frozen()
        completed = feed(seat, 0, 10000)
        seat.reset()
        result = seat.update(None, observation(), 10100)
        self.assertEqual(result.seat_roi, completed.seat_roi)
        self.assertEqual(result.reselection_count, 1)
        self.assertEqual(result.last_reselection_time_seconds, 10)
        self.assertEqual(result.last_reselection_roi, completed.seat_roi)
        self.assertEqual(result.last_reselection_sample_count, 100)
        self.assertEqual(result.reselect_history_seconds, 0)
        self.assertEqual(result.reselect_sample_count, 1)
        self.assertIsNone(result.reselection_event)

    def test_manual_reference_clears_history_but_keeps_update_count(self):
        seat = frozen()
        feed(seat, 0, 10000)
        seat.cancel(10100)
        self.assertTrue(seat.set_manual_roi(ROI, 10110, SHAPE))
        result = seat.update(None, observation(), 10110)
        self.assertEqual(result.reference_source, 'manual')
        self.assertEqual(result.reference_version, 3)
        self.assertEqual(result.reselection_count, 1)
        self.assertEqual(result.reselect_history_seconds, 0)
        self.assertEqual(result.reselect_sample_count, 1)

    def test_full_reset_clears_reference_and_last_update(self):
        seat = frozen()
        feed(seat, 0, 10000)
        seat.reset(preserve_reference=False)
        result = seat.update(None, observation(), 0)
        self.assertIsNone(result.seat_roi)
        self.assertEqual(result.reference_version, 0)
        self.assertEqual(result.reselection_count, 0)
        self.assertIsNone(result.last_reselection_time_seconds)
        self.assertIsNone(result.last_reselection_roi)
        self.assertEqual(result.last_reselection_sample_count, 0)

    def test_update_event_only_on_event_frame_and_new_history_starts_fresh(self):
        seat = frozen()
        done = feed(seat, 0, 10000)
        self.assertIsNotNone(done.reselection_event)
        later = seat.update(None, observation(), 10100)
        self.assertIsNone(later.reselection_event)
        self.assertEqual(later.reselect_history_seconds, 0)
        self.assertEqual(later.reselect_sample_count, 1)
        self.assertEqual(later.reselection_count, 1)
        self.assertEqual(later.iou, 1)

    def test_replacement_recomputes_iou_and_clears_old_candidate_clock(self):
        # Custom low-coverage threshold overlaps the IoU band. A long wait
        # permits reference replacement while still only a candidate.
        seat = frozen(coverage_threshold=.8, departure_seconds=20)
        before = feed(seat, 0, 9900)
        self.assertEqual(before.state, 'candidate')
        done = seat.update(None, observation(), 10000)
        self.assertEqual(done.iou, 1)
        self.assertEqual(done.state, 'seated')
        self.assertEqual(done.departure_condition_seconds, 0)
        self.assertIsNone(done.departure_event)
        self.assertEqual(done.reference_version, 2)

    def test_nonzero_source_start_uses_elapsed_source_time(self):
        result = feed(frozen(), 100000, 110000)
        self.assertEqual(result.reselection_event['source_time_seconds'], 110)
        self.assertEqual(result.reselection_event['average_start_exclusive_seconds'], 100)
        self.assertEqual(result.reselection_event['average_end_inclusive_seconds'], 110)
        self.assertEqual(result.reselection_event['sample_count'], 100)

    def test_independent_configurable_band_and_average_durations(self):
        seat = frozen(reselect_seconds=1, reselect_average_seconds=.4, min_samples=3)
        for ms in range(0, 1001, 100):
            dx = 170 if ms <= 600 else 90
            result = seat.update(None, observation(dx), ms)
        self.assertEqual(result.reselection_count, 1)
        self.assertEqual(result.reselection_event['average_start_exclusive_seconds'], .6)
        self.assertEqual(result.reselection_event['sample_count'], 4)
        np.testing.assert_allclose(result.seat_roi, np.asarray(ROI)+[90, 0, 90, 0])


if __name__ == '__main__':
    unittest.main()
