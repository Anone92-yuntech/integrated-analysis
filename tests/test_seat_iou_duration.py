"""Observed-IoU departure timing, fresh confirmation events, and return gate."""
import io
import unittest

import numpy as np

from behavior_engine import BehaviorEngine
from seat_detection import SeatConfig, SeatDetector
from window_log import WindowLog
from test_seat_integrated import analysis, pose, shifted, track


ROI = (100, 100, 200, 300)
SHAPE = (600, 1000, 3)


def feed(seat, start, end, *, dx=300, toy=None, detected=None, key=None):
    result = None
    for ms in range(start, end + 1, 100):
        result = seat.update(None, shifted(dx), ms, frame_shape=SHAPE,
                             identity_key=key, toy_trigger=toy,
                             mediapipe_detected=detected)
    return result


class ObservedIouDepartureTests(unittest.TestCase):
    def test_default_candidate_at_999ms_confirms_once_at_1000ms(self):
        seat = SeatDetector(roi=ROI)
        self.assertEqual(feed(seat, 0, 900).state, 'candidate')
        almost = seat.update(None, shifted(300), 999)
        self.assertEqual(almost.state, 'candidate')
        self.assertIsNone(almost.departure_event)
        confirmed = seat.update(None, shifted(300), 1000)
        self.assertEqual(confirmed.state, 'away')
        self.assertEqual(confirmed.departure_event['source_time_seconds'], 1)
        self.assertIsNone(seat.update(None, shifted(300), 1100).departure_event)

    def test_default_one_second_and_old_constructor_alias(self):
        self.assertEqual(SeatConfig().departure_seconds, 1)
        self.assertIsNone(SeatConfig().departure_no_toy_seconds)
        self.assertEqual(SeatConfig(departure_no_toy_seconds=4).departure_seconds, 4)
        for key in ('departure_seconds', 'departure_no_toy_seconds'):
            for value in (0, -1, float('nan'), float('inf'), True):
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    SeatConfig(**{key: value})

    def test_candidate_at_1999ms_confirms_at_2000ms(self):
        seat = SeatDetector(SeatConfig(departure_seconds=2), roi=ROI)
        self.assertEqual(feed(seat, 0, 1900).state, 'candidate')
        almost = seat.update(None, shifted(300), 1999)
        self.assertEqual(almost.state, 'candidate')
        self.assertEqual(almost.departure_condition_seconds, 1.999)
        self.assertIsNone(almost.departure_event)
        confirmed = seat.update(None, shifted(300), 2000)
        self.assertEqual(confirmed.state, 'away')
        self.assertEqual(confirmed.departure_condition_seconds, 2)
        self.assertEqual(confirmed.departure_event, {
            'source_time_seconds': 2, 'condition_start_seconds': 0,
            'iou': 0, 'coverage': 0, 'seat_roi': list(ROI), 'reference_version': 1})

    def test_all_toy_and_pose_states_have_same_low_iou_timing(self):
        for toy in (True, False, None):
            for detected in (True, False, None):
                with self.subTest(toy=toy, detected=detected):
                    result = feed(SeatDetector(SeatConfig(departure_seconds=2), roi=ROI), 0, 2000,
                                  toy=toy, detected=detected)
                    self.assertEqual(result.state, 'away')
                    self.assertEqual(result.departure_condition_seconds, 2)
                    self.assertIs(result.toy_trigger, toy)

    def test_alternating_toy_pose_values_do_not_reset(self):
        seat = SeatDetector(SeatConfig(departure_seconds=2), roi=ROI)
        for index, ms in enumerate(range(0, 2001, 100)):
            result = seat.update(None, shifted(300), ms,
                toy_trigger=(True, False, None)[index % 3],
                mediapipe_detected=bool(index % 2))
            self.assertEqual(result.departure_condition_seconds, ms/1000)
        self.assertEqual(result.state, 'away')

    def test_inside_time_cannot_preaccumulate(self):
        seat = SeatDetector(SeatConfig(departure_seconds=2), roi=ROI)
        self.assertEqual(feed(seat, 0, 3000, dx=0).state, 'seated')
        self.assertEqual(feed(seat, 3100, 5000).state, 'candidate')
        self.assertEqual(seat.update(None, shifted(300), 5100).state, 'away')

    def test_half_coverage_breaks_timer(self):
        seat = SeatDetector(SeatConfig(departure_seconds=2), roi=(150, 150, 450, 450))
        for ms in range(0, 1901, 100):
            seat.update(None, track((301, 150, 601, 450)), ms)
        boundary = seat.update(None, track((300, 150, 600, 450)), 2000)
        self.assertEqual(boundary.coverage, .5)
        self.assertEqual(boundary.state, 'seated')
        self.assertFalse(boundary.departure_condition_active)
        for ms in range(2100, 4001, 100):
            pending = seat.update(None, track((301, 150, 601, 450)), ms)
        self.assertEqual(pending.state, 'candidate')
        self.assertEqual(seat.update(None, track((301, 150, 601, 450)), 4100).state, 'away')

    def test_missing_prediction_invalid_and_outside_restart(self):
        unavailable = (None, shifted(300, observed=False),
                       track((100, 100, np.nan, 300)), shifted(2000))
        for missing in unavailable:
            with self.subTest(missing=missing):
                seat = SeatDetector(SeatConfig(departure_seconds=2), roi=ROI)
                feed(seat, 0, 1900)
                result = seat.update(None, missing, 2000, frame_shape=SHAPE)
                self.assertEqual(result.state, 'unknown')
                self.assertEqual(result.departure_condition_seconds, 0)
                self.assertEqual(feed(seat, 2100, 4000).state, 'candidate')
                self.assertEqual(seat.update(None, shifted(300), 4100).state, 'away')

    def test_gap_restarts_without_unobserved_time(self):
        seat = SeatDetector(SeatConfig(departure_seconds=2), roi=ROI)
        feed(seat, 0, 1900)
        restarted = seat.update(None, shifted(300), 2200)
        self.assertEqual(restarted.departure_condition_seconds, 0)
        self.assertEqual(feed(seat, 2300, 4100).state, 'candidate')
        self.assertEqual(seat.update(None, shifted(300), 4200).state, 'away')

    def test_exact_maximum_gap_continues(self):
        seat = SeatDetector(SeatConfig(departure_seconds=2), roi=ROI)
        feed(seat, 0, 1000)
        self.assertEqual(seat.update(None, shifted(300), 1250).departure_condition_seconds, 1.25)

    def test_identity_generation_and_r_preserve_seat_but_reset_timer(self):
        for reset in ('identity', 'generation', 'r'):
            with self.subTest(reset=reset):
                seat = SeatDetector(SeatConfig(departure_seconds=2), roi=ROI)
                feed(seat, 0, 1900, key=(1, 1))
                if reset == 'r':
                    seat.reset()
                key = (1, 2) if reset == 'identity' else (2, 1) if reset == 'generation' else (1, 1)
                result = seat.update(None, shifted(300), 2000, identity_key=key)
                self.assertEqual(result.departure_condition_seconds, 0)
                self.assertEqual(result.state, 'candidate')
                self.assertEqual(result.seat_roi, ROI)

    def test_cancel_new_reference_resets_timer(self):
        seat = SeatDetector(SeatConfig(departure_seconds=2), roi=ROI)
        feed(seat, 0, 1900)
        seat.cancel(2000)
        self.assertTrue(seat.set_manual_roi(ROI, 2010, SHAPE))
        result = seat.update(None, shifted(300), 2010)
        self.assertEqual(result.departure_condition_seconds, 0)
        self.assertEqual(result.reference_version, 2)

    def test_no_toy_legacy_diagnostic_does_not_control_departure(self):
        seat = SeatDetector(SeatConfig(departure_seconds=2), roi=ROI)
        feed(seat, 0, 1900, toy=False, detected=True)
        result = seat.update(None, shifted(300), 2000, toy_trigger=True, mediapipe_detected=True)
        self.assertEqual(result.no_toy_seconds, 0)
        self.assertEqual(result.departure_condition_seconds, 2)
        self.assertEqual(result.state, 'away')

    def test_diagnostic_boolean_validation(self):
        for key in ('toy_trigger', 'mediapipe_detected'):
            for value in (0, 1, 'False', np.bool_(False)):
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    SeatDetector(SeatConfig(departure_seconds=2), roi=ROI).update(None, shifted(300), 0, **{key: value})

    def test_confirmation_event_only_on_first_confirmed_frame(self):
        seat = SeatDetector(SeatConfig(departure_seconds=2), roi=ROI)
        ready = feed(seat, 0, 2000)
        self.assertIsNotNone(ready.departure_event)
        for ms in range(2100, 3001, 100):
            result = seat.update(None, shifted(300), ms)
            self.assertEqual(result.state, 'away')
            self.assertIsNone(result.departure_event)

    def test_new_episode_after_high_iou_can_emit_another_confirmation(self):
        seat = SeatDetector(SeatConfig(departure_seconds=2), roi=ROI)
        feed(seat, 0, 2000)
        seat.update(pose(), track(), 2100)
        result = feed(seat, 2200, 4200)
        self.assertEqual(result.departure_event['source_time_seconds'], 4.2)
        self.assertEqual(result.departure_event['condition_start_seconds'], 2.2)

    def test_loss_after_confirmation_requires_fresh_two_seconds_and_event(self):
        seat = SeatDetector(SeatConfig(departure_seconds=2), roi=ROI)
        feed(seat, 0, 2000)
        seat.update(None, None, 2100)
        self.assertEqual(feed(seat, 2200, 4100).state, 'candidate')
        ready = seat.update(None, shifted(300), 4200)
        self.assertEqual(ready.departure_event['source_time_seconds'], 4.2)

    def test_toy_contact_cannot_clear_return_requirement(self):
        seat = SeatDetector(SeatConfig(departure_seconds=2), roi=ROI)
        feed(seat, 0, 2000)
        waiting = seat.update(None, track(), 2100, toy_trigger=True, mediapipe_detected=True)
        self.assertEqual(waiting.state, 'seated')
        self.assertEqual(waiting.detail, 'awaiting_return_pose')
        self.assertTrue(waiting.return_required)
        self.assertFalse(waiting.departure_condition_active)
        returned = seat.update(pose(), track(), 2200)
        self.assertEqual(returned.state, 'seated')
        self.assertFalse(returned.return_required)


class DepartureWindowTests(unittest.TestCase):
    def test_default_one_second_confirmation_keeps_five_frame_csv_gate(self):
        for end_ms, expected_active, label in ((1300, 4, 0), (1400, 5, 1)):
            with self.subTest(end_ms=end_ms):
                engine = BehaviorEngine(seat_roi=ROI)
                log = WindowLog(io.StringIO())
                for index, ms in enumerate(range(0, end_ms+1, 100)):
                    result = engine.update(analysis(ms, dx=300), SHAPE)
                    log.add(ms, 1, 1, None, 2, result.statuses, source_frame_index=index)
                log.finish(end_seconds=(end_ms+100)/1000)
                self.assertEqual(log.rows[0]['seat_leave_active_frames'], expected_active)
                self.assertEqual(log.rows[0]['seat_leave_unknown_frames'], 10)
                self.assertEqual(log.rows[0]['seat_leave'], label)

    def test_candidate_frames_not_backfilled(self):
        for end_ms, expected_active, expected_label in ((2300, 4, 0), (2400, 5, 1)):
            with self.subTest(end_ms=end_ms):
                engine = BehaviorEngine(seat_config=SeatConfig(departure_seconds=2), seat_roi=ROI)
                log = WindowLog(io.StringIO())
                for index, ms in enumerate(range(0, end_ms+1, 100)):
                    result = engine.update(analysis(ms, dx=300), SHAPE,
                                           toy_trigger=True, mediapipe_detected=True)
                    log.add(ms, 1, 1, True, 2, result.statuses, source_frame_index=index)
                log.finish(end_seconds=(end_ms+100)/1000)
                self.assertEqual(log.rows[0]['seat_leave_active_frames'], expected_active)
                self.assertEqual(log.rows[0]['seat_leave_unknown_frames'], 20)
                self.assertEqual(log.rows[0]['seat_leave'], expected_label)

    def test_timer_crosses_fixed_window(self):
        engine = BehaviorEngine(seat_config=SeatConfig(departure_seconds=2), seat_roi=ROI)
        log = WindowLog(io.StringIO())
        frames = {}
        for index, ms in enumerate(range(4000, 6401, 100)):
            result = engine.update(analysis(ms, dx=300), SHAPE)
            frames[ms] = result
            log.add(ms, 1, 1, None, 2, result.statuses, source_frame_index=index)
        log.finish(end_seconds=6.5)
        self.assertEqual(frames[5000].seat.departure_condition_seconds, 1)
        self.assertEqual(frames[5900].statuses['seat_leave'], 'candidate')
        self.assertEqual(frames[6000].statuses['seat_leave'], 'active')
        self.assertEqual([r['seat_leave_active_frames'] for r in log.rows], [0, 5])
        self.assertEqual([r['seat_leave'] for r in log.rows], [0, 1])


if __name__ == '__main__':
    unittest.main()
