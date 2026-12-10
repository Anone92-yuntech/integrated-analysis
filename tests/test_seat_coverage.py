"""Seat-area denominator, arm expansion, return semantics and timing contracts."""
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest

from behavior_engine import BehaviorEngine
import integrated_app as app
from seat_detection import SeatConfig, SeatDetector
from window_log import WindowLog
from tests.test_seat_integrated import track, analysis


ROI = (100, 100, 200, 300)
EXPANDED = (0, 50, 400, 350)
HALF = (0, 100, 150, 300)
LOW = (0, 100, 149.9, 300)


def feed(detector, box, start=0, end=1000):
    for ms in range(start, end+1, 100):
        result = detector.update(None, track(box), ms, frame_shape=(600, 1000, 3))
    return result


class SeatCoverageTests(unittest.TestCase):
    def test_expanded_arms_keep_full_coverage_despite_small_iou(self):
        result = feed(SeatDetector(roi=ROI), EXPANDED, end=11000)
        self.assertEqual(result.coverage, 1)
        self.assertAlmostEqual(result.iou, 1/6)
        self.assertEqual(result.state, 'seated')
        self.assertEqual(result.departure_condition_seconds, 0)
        self.assertEqual(result.reselection_count, 0)
        self.assertEqual(result.seat_roi, ROI)

    def test_half_is_seated_even_when_person_center_is_outside(self):
        result = feed(SeatDetector(roi=ROI), HALF)
        self.assertEqual(result.coverage, .5)
        self.assertEqual(result.iou, .25)
        self.assertEqual(result.state, 'seated')

    def test_low_coverage_confirms_at_one_second_with_both_metrics(self):
        item = SeatDetector(roi=ROI)
        self.assertEqual(feed(item, LOW, end=900).state, 'candidate')
        self.assertEqual(item.update(None, track(LOW), 999).state, 'candidate')
        done = item.update(None, track(LOW), 1000)
        self.assertEqual(done.state, 'away')
        self.assertAlmostEqual(done.coverage, .499)
        self.assertAlmostEqual(done.departure_event['coverage'], .499)
        self.assertEqual(done.departure_event['iou'], done.iou)
        self.assertEqual(done.departure_event['source_time_seconds'], 1)

    def test_small_person_box_uses_seat_area_not_person_area(self):
        result = feed(SeatDetector(roi=ROI), (125, 150, 175, 250))
        self.assertEqual(result.coverage, .25)
        self.assertEqual(result.state, 'away')

    def test_intersection_is_two_dimensional(self):
        result = feed(SeatDetector(roi=ROI), (150, 200, 250, 400))
        self.assertEqual(result.coverage, .25)

    def test_half_coverage_breaks_departure_clock(self):
        item = SeatDetector(roi=ROI)
        feed(item, LOW, end=900)
        returned = item.update(None, track(HALF), 1000)
        self.assertEqual(returned.state, 'seated')
        self.assertEqual(returned.departure_condition_seconds, 0)
        self.assertEqual(feed(item, LOW, start=1100, end=2000).state, 'candidate')
        done = item.update(None, track(LOW), 2100)
        self.assertEqual(done.departure_event['condition_start_seconds'], 1.1)

    def test_coverage_return_is_seated_while_updates_wait_for_trusted_return(self):
        item = SeatDetector(roi=ROI)
        self.assertEqual(feed(item, LOW).state, 'away')
        returned = item.update(None, track(HALF), 1100)
        self.assertEqual(returned.state, 'seated')
        self.assertTrue(returned.return_required)
        self.assertFalse(returned.departure_condition_active)
        self.assertEqual(returned.reselect_band_seconds, 0)

    def test_prediction_cannot_supply_coverage_or_departure_time(self):
        item = SeatDetector(roi=ROI)
        feed(item, LOW, end=900)
        missing = item.update(None, track(LOW, observed=False), 1000)
        self.assertIsNone(missing.coverage)
        self.assertEqual(missing.state, 'unknown')
        self.assertEqual(missing.departure_condition_seconds, 0)

    def test_iou_band_does_not_change_to_coverage_band(self):
        result = feed(SeatDetector(roi=ROI), (140, 100, 240, 300), end=11000)
        self.assertEqual(result.coverage, .6)
        self.assertLess(result.iou, .5)
        self.assertEqual(result.reselection_count, 0)
        self.assertEqual(result.reselect_band_seconds, 0)

    def test_coverage_threshold_settings_and_old_alias(self):
        self.assertEqual(SeatConfig().coverage_threshold, .5)
        self.assertEqual(SeatConfig(iou_threshold=.6).coverage_threshold, .6)
        for value in (0, -1, 1.1, True, float('nan')):
            with self.subTest(value=value), self.assertRaises(ValueError):
                SeatConfig(coverage_threshold=value)
        with tempfile.TemporaryDirectory() as directory:
            settings = Path(directory)/'settings.json'
            settings.write_text(json.dumps({'seat_iou_threshold': .6}))
            args = app.parse_args(['--settings', str(settings)])
            self.assertEqual(args.seat_coverage_threshold, .6)
            args = app.parse_args(['--settings', str(settings), '--seat-coverage-threshold', '.7'])
            self.assertEqual(args.seat_coverage_threshold, .7)
            args = app.parse_args(['--settings', str(settings), '--seat-iou-threshold', '.8'])
            self.assertEqual(args.seat_coverage_threshold, .8)

    def test_new_coverage_metric_keeps_csv_five_confirmed_frames_gate(self):
        for end_ms, label in ((1300, 0), (1400, 1)):
            with self.subTest(end_ms=end_ms):
                engine = BehaviorEngine(seat_roi=ROI)
                stream = io.StringIO()
                logger = WindowLog(stream)
                for index, ms in enumerate(range(0, end_ms+1, 100)):
                    observation = analysis(ms)
                    observation.tracks = [track(LOW)]
                    observed = engine.update(observation, (600, 1000, 3))
                    logger.add(ms, 1, 1, None, 2, observed.statuses,
                               source_frame_index=index, seat_diagnostics=observed.metrics['seat'])
                logger.finish(end_seconds=(end_ms+100)/1000)
                row = list(csv.DictReader(io.StringIO(stream.getvalue())))[0]
                self.assertEqual(int(row['seat_leave']), label)
                event = json.loads(row['seat_departure_events_json'])[0]
                self.assertAlmostEqual(event['coverage'], .499)
                self.assertEqual(event['source_time_seconds'], 1)


if __name__ == '__main__':
    unittest.main()
