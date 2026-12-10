"""Cancel stale seats only after continuous simultaneous box/pose loss."""
from types import SimpleNamespace
import unittest

import numpy as np

from behavior_engine import BehaviorEngine
from seat_detection import SeatConfig, SeatDetector
from test_seat_integrated import analysis, pose, track


ROI = (100., 100., 200., 300.)
SHAPE = (480, 640, 3)


def frozen(**config):
    return SeatDetector(SeatConfig(**config), roi=ROI)


def missing(detector, start, end, *, key=None, pose_value=None, detected=False):
    result = None
    for ms in range(start, end + 1, 100):
        result = detector.update(pose_value, None, ms, frame_shape=SHAPE,
                                 identity_key=key, mediapipe_detected=detected)
    return result


class DualTrackingLossTests(unittest.TestCase):
    def test_threshold_is_strictly_greater_than_one_point_five_seconds(self):
        detector = frozen()
        boundary = missing(detector, 0, 1500)
        self.assertEqual(boundary.dual_loss_seconds, 1.5)
        self.assertEqual(boundary.seat_roi, ROI)
        self.assertIsNone(boundary.invalidation_event)
        cancelled = detector.update(None, None, 1501, frame_shape=SHAPE)
        self.assertFalse(detector.baseline_ready)
        self.assertIsNone(cancelled.seat_roi)
        self.assertEqual(cancelled.detail, 'seat_cancelled_dual_tracking_loss')
        self.assertEqual(cancelled.invalidation_count, 1)
        self.assertEqual(cancelled.invalidation_event, {
            'source_time_seconds': 1.501, 'loss_start_seconds': 0,
            'loss_seconds': 1.501, 'previous_roi': list(ROI),
            'reference_version': 1,
            'reason': 'both_person_box_and_pose_unavailable'})
        later = missing(detector, 1600, 3000)
        self.assertEqual(later.invalidation_count, 1)
        self.assertIsNone(later.invalidation_event)

    def test_valid_real_box_alone_preserves_seat(self):
        detector = frozen()
        for ms in range(0, 3001, 100):
            result = detector.update(None, track(), ms, frame_shape=SHAPE,
                                     mediapipe_detected=False)
        self.assertEqual(result.seat_roi, ROI)
        self.assertFalse(result.dual_loss_active)
        self.assertEqual(result.dual_loss_seconds, 0)

    def test_valid_pose_alone_preserves_seat_without_box(self):
        detector = frozen()
        for ms in range(0, 3001, 100):
            result = detector.update(pose(), None, ms, frame_shape=SHAPE)
        self.assertEqual(result.seat_roi, ROI)
        self.assertTrue(result.mediapipe_detected)
        self.assertFalse(result.dual_loss_active)
        self.assertEqual(result.state, 'unknown')  # no new box-based evidence

    def test_explicit_upstream_pose_evidence_is_independent_of_box(self):
        detector = frozen()
        result = missing(detector, 0, 3000, detected=True)
        self.assertEqual(result.seat_roi, ROI)
        self.assertFalse(result.dual_loss_active)

    def test_pose_fallback_checks_confidence_and_geometry(self):
        bad_confidence = pose()
        bad_confidence.visibility[:] = .69
        bad_presence = pose()
        bad_presence.presence[:] = .69
        bad_geometry = pose()
        bad_geometry.points[12] = bad_geometry.points[11]
        outside = pose()
        outside.points[:, 0] += 1000
        invalid = [object(), SimpleNamespace(), bad_confidence, bad_presence,
                   bad_geometry, outside]
        for skeleton in invalid:
            with self.subTest(skeleton=type(skeleton).__name__):
                detector = frozen()
                for ms in range(0, 1601, 100):
                    result = detector.update(skeleton, None, ms, frame_shape=SHAPE)
                self.assertFalse(result.mediapipe_detected)
                self.assertIsNone(result.seat_roi)
                self.assertEqual(result.invalidation_count, 1)
        good = pose()
        good.visibility[:] = good.presence[:] = .7
        detector = frozen()
        result = missing(detector, 0, 2000, pose_value=good, detected=None)
        self.assertEqual(result.seat_roi, ROI)

    def test_false_upstream_pose_flag_overrides_raw_pose_presence(self):
        detector = frozen()
        result = missing(detector, 0, 1600, pose_value=pose(), detected=False)
        self.assertIsNone(result.seat_roi)

    def test_prediction_invalid_and_outside_boxes_are_not_valid_tracking(self):
        bad_tracks = [track(observed=False), track((100, 100, 100, 300)),
                      track((100, 100, np.nan, 300)), track((900, 100, 1000, 300))]
        for observation in bad_tracks:
            with self.subTest(observation=observation):
                detector = frozen()
                for ms in range(0, 1601, 100):
                    result = detector.update(None, observation, ms, frame_shape=SHAPE)
                self.assertIsNone(result.seat_roi)
                self.assertEqual(result.invalidation_count, 1)

    def test_either_recovery_restarts_the_failure_clock(self):
        for recovery_pose, recovery_track, flag in ((None, track(), False),
                                                    (pose(), None, None)):
            with self.subTest(box_recovers=recovery_track is not None):
                detector = frozen()
                missing(detector, 0, 1000)
                recovered = detector.update(recovery_pose, recovery_track, 1100,
                    frame_shape=SHAPE, mediapipe_detected=flag)
                self.assertEqual(recovered.dual_loss_seconds, 0)
                self.assertFalse(recovered.dual_loss_active)
                exact = missing(detector, 1200, 2700)
                self.assertEqual(exact.seat_roi, ROI)
                cancelled = detector.update(None, None, 2701, frame_shape=SHAPE)
                self.assertEqual(cancelled.invalidation_event['loss_start_seconds'], 1.2)

    def test_key_changes_during_loss_do_not_defeat_guard(self):
        detector = frozen()
        for ms in range(0, 1601, 100):
            result = detector.update(None, None, ms, frame_shape=SHAPE,
                                     identity_key=(ms + 1, None))
        self.assertIsNone(result.seat_roi)
        self.assertEqual(result.dual_loss_seconds, 1.6)

    def test_soft_resets_during_loss_do_not_defeat_guard(self):
        detector = frozen()
        for ms in range(0, 1601, 100):
            detector.reset(preserve_reference=True)
            result = detector.update(None, None, ms, frame_shape=SHAPE,
                                     identity_key=(ms + 1, None))
        self.assertIsNone(result.seat_roi)
        self.assertEqual(result.invalidation_count, 1)

    def test_real_behavior_reselection_resets_still_cancel_stale_seat(self):
        engine = BehaviorEngine(seat_roi=ROI)
        for ms in range(0, 1601, 100):
            engine.reset()
            source = analysis(ms, target_id=None, generation=ms + 1)
            result = engine.update(source, SHAPE)
        self.assertIsNone(engine.seat_roi)
        self.assertEqual(result.seat.invalidation_count, 1)
        self.assertEqual(result.statuses['seat_leave'], 'unknown')

    def test_unobserved_source_gap_restarts_clock_without_fabricating_loss(self):
        detector = frozen()
        missing(detector, 0, 1400)
        after_gap = detector.update(None, None, 2000, frame_shape=SHAPE)
        self.assertEqual(after_gap.dual_loss_seconds, 0)
        self.assertEqual(after_gap.seat_roi, ROI)
        self.assertEqual(missing(detector, 2100, 3500).seat_roi, ROI)
        cancelled = detector.update(None, None, 3501, frame_shape=SHAPE)
        self.assertEqual(cancelled.invalidation_event['loss_start_seconds'], 2)

    def test_explicit_cancel_and_manual_freeze_restart_guard(self):
        detector = frozen()
        missing(detector, 0, 1000)
        detector.cancel(1050)
        self.assertTrue(detector.manual_available(1050))
        self.assertTrue(detector.set_manual_roi(ROI, 1100, SHAPE))
        boundary = missing(detector, 1200, 2700)
        self.assertEqual(boundary.seat_roi, ROI)
        cancelled = detector.update(None, None, 2701, frame_shape=SHAPE)
        self.assertIsNone(cancelled.seat_roi)
        self.assertEqual(cancelled.invalidation_event['reference_version'], 2)
        self.assertFalse(detector.manual_available(2701))
        self.assertIsNone(detector.manual_deadline_ms)

    def test_full_reset_clears_guard_and_counts_and_allows_new_clock(self):
        detector = frozen()
        self.assertEqual(missing(detector, 0, 1600).invalidation_count, 1)
        detector.reset(preserve_reference=False)
        result = detector.update(None, None, 0, frame_shape=SHAPE)
        self.assertEqual(result.invalidation_count, 0)
        self.assertEqual(result.dual_loss_seconds, 0)
        self.assertIsNone(result.invalidation_event)

    def test_no_reference_never_emits_repeated_cancellation_events(self):
        detector = SeatDetector()
        result = missing(detector, 0, 4000)
        self.assertEqual(result.invalidation_count, 0)
        self.assertIsNone(result.invalidation_event)
        self.assertIsNone(result.seat_roi)

    def test_recovery_rebuilds_from_fresh_ten_second_stable_boxes(self):
        detector = frozen()
        cancelled = missing(detector, 0, 1600)
        self.assertIsNone(cancelled.seat_roi)
        self.assertEqual(cancelled.calibration_samples, 0)
        self.assertEqual(cancelled.reselect_sample_count, 0)
        self.assertFalse(detector.manual_available(1600))
        new_roi = (300., 100., 400., 300.)
        for ms in range(1700, 11700, 100):
            result = detector.update(None, track(new_roi), ms, frame_shape=SHAPE)
            self.assertEqual(result.state, 'calibrating')
            self.assertIsNone(result.seat_roi)
            self.assertFalse(result.dual_loss_active)
        result = detector.update(None, track(new_roi), 11700, frame_shape=SHAPE)
        self.assertEqual(result.seat_roi, new_roi)
        self.assertEqual(result.reference_source, 'automatic')
        self.assertEqual(result.reference_version, 2)
        self.assertEqual(result.invalidation_count, 1)

    def test_cancellation_clears_away_latch_and_continuous_departure(self):
        detector = frozen()
        for ms in range(0, 2001, 100):
            result = detector.update(None, track((400, 100, 500, 300)), ms,
                                     frame_shape=SHAPE)
        self.assertTrue(result.return_required)
        self.assertEqual(result.state, 'away')
        self.assertEqual(missing(detector, 2100, 3600).seat_roi, ROI)
        cancelled = detector.update(None, None, 3601, frame_shape=SHAPE)
        self.assertIsNone(cancelled.seat_roi)
        self.assertFalse(cancelled.return_required)
        self.assertEqual(cancelled.departure_condition_seconds, 0)
        self.assertFalse(cancelled.departure_condition_active)

    def test_tracking_loss_seconds_configuration_is_finite_positive(self):
        self.assertEqual(SeatConfig().tracking_loss_seconds, 1.5)
        for value in (0, -1, True, float('nan'), float('inf')):
            with self.subTest(value=value), self.assertRaises(ValueError):
                SeatConfig(tracking_loss_seconds=value)
        detector = frozen(tracking_loss_seconds=.3)
        self.assertEqual(missing(detector, 0, 300).seat_roi, ROI)
        self.assertIsNone(detector.update(None, None, 301, frame_shape=SHAPE).seat_roi)


if __name__ == '__main__':
    unittest.main()
