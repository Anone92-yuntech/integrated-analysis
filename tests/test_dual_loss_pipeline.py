"""Video/controller integration for the video-wide simultaneous-loss guard.

Only capture and neural/tracking inference outputs are synthetic. The behavior,
seat state machine, CSV writer and independent verifier remain real.
"""
from contextlib import ExitStack
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np

import integrated_app as app
from behavior_engine import BehaviorEngine
from seat_detection import SeatConfig
from target_selection import MappedPose, TrackObservation
from tracking_pipeline import FrameAnalysis, PipelineConfig
from verify_windows import verify_windows


OLD_ROI = (100., 100., 200., 300.)
NEW_ROI = (400., 100., 500., 300.)
FRAME_SHAPE = (480, 640, 3)


def mapped_pose(box=OLD_ROI, confidence=1.):
    center = (box[0] + box[2]) / 2
    points = np.full((33, 2), [center, box[1] + 60.], dtype=float)
    points[11] = [center - 25., box[1] + 100.]
    points[12] = [center + 25., box[1] + 100.]
    return MappedPose(points, np.full(33, confidence), np.full(33, confidence))


def analysis(ms, *, box=OLD_ROI, has_pose=False, generation=1,
             target_id=7, state=None, confidence=1.):
    tracks = ([] if box is None else
              [TrackObservation(target_id, np.asarray(box, dtype=float), True, 100, 0, ms)])
    pose = mapped_pose(box or OLD_ROI, confidence) if has_pose else None
    if state is None:
        state = 'locked' if has_pose else 'pose_uncertain' if box is not None else 'waiting'
    return FrameAnalysis(tracks, target_id, pose, state, 'synthetic_current_observation',
                         {} if target_id is None else {target_id: {'median_width': 50.}},
                         ms, selection_generation=generation)


class RecordingEngine(BehaviorEngine):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.results = []

    def update(self, observed, shape, **kwargs):
        result = super().update(observed, shape, **kwargs)
        self.results.append((observed.timestamp_ms, result))
        return result


class SyntheticCapture:
    def __init__(self, observations):
        self.observations = observations
        self.index = 0
        self.frame = np.zeros(FRAME_SHAPE, np.uint8)
        self.release = Mock()

    def isOpened(self):
        return True

    def get(self, prop):
        if prop == app.cv2.CAP_PROP_FPS:
            return 10.
        if prop == app.cv2.CAP_PROP_FRAME_COUNT:
            return len(self.observations)
        if prop == app.cv2.CAP_PROP_POS_MSEC:
            return self.observations[max(0, self.index - 1)].timestamp_ms
        if prop == app.cv2.CAP_PROP_POS_FRAMES:
            return self.index
        return 0.

    def read(self):
        if self.index == len(self.observations):
            return False, None
        self.index += 1
        return True, self.frame.copy()


def video_scenario(output_root, *, frame_log):
    """Return exact controller output plus inspectable real state transitions."""
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    observations = [analysis(0, has_pose=True)]
    observations += [analysis(ms, box=None, target_id=None, generation=ms // 100 + 1)
                     for ms in range(100, 2200, 100)]
    observations += [analysis(ms, box=NEW_ROI, has_pose=True, generation=30)
                     for ms in range(2200, 12201, 100)]
    capture = SyntheticCapture(observations)
    args = app.build_parser().parse_args([])
    args.output = output_root / 'logs'
    args.headless = True
    args.frame_log = frame_log
    args.export_video = False
    args.max_frames = len(observations)
    args.target_id = None
    for name in ('toy_model', 'emotion_model', 'pose_model', 'detector_model'):
        model = output_root / (name + '.fixture')
        model.write_bytes(b'synthetic-model-reference-only')
        setattr(args, name, model)
    pipeline = NS(close=Mock())

    class InferenceFixtures:
        def process(self, frame, timestamp, frame_index):
            selected = observations[frame_index]
            assert selected.timestamp_ms == timestamp
            return NS(tracking=selected, playing=None, detail='synthetic_no_toy',
                      toy_boxes=[], hand_boxes=[])

        def close(self):
            pipeline.close()

    engines = []

    def make_engine(motion_config, seat_config):
        engine = RecordingEngine(motion_config, seat_config, seat_roi=OLD_ROI)
        engines.append(engine)
        return engine

    emotion = NS(device='cpu', process=Mock(return_value=NS(
        label=2, probability=None, detail='synthetic_no_face', face_bbox=None)))
    with ExitStack() as stack:
        stack.enter_context(patch.object(app, 'TrackingPipeline', return_value=pipeline))
        stack.enter_context(patch.object(app, 'AttentionAnalyzer', return_value=InferenceFixtures()))
        stack.enter_context(patch.object(app, 'BehaviorEngine', side_effect=make_engine))
        stack.enter_context(patch.object(app.cv2, 'VideoCapture', return_value=capture))
        stack.enter_context(patch.object(app.cv2, 'imshow', side_effect=AssertionError('headless UI call')))
        stack.enter_context(patch.object(app.cv2, 'waitKey', side_effect=AssertionError('headless UI call')))
        stack.enter_context(patch('builtins.print'))
        completed = app.play_video(output_root / 'synthetic-dual-loss.mp4',
            NS(provenance={'test': True}), NS(names={0: 'toy'}), emotion,
            args, PipelineConfig(), SeatConfig())
    assert completed
    with next(args.output.glob('*_windows.csv')).open(encoding='utf-8-sig', newline='') as stream:
        windows = list(csv.DictReader(stream))
    metadata = json.loads(next(args.output.glob('*_metadata.json')).read_text(encoding='utf-8'))
    frame_path = next(args.output.glob('*_frames.csv')) if frame_log else None
    frames = []
    if frame_path:
        with frame_path.open(encoding='utf-8-sig', newline='') as stream:
            frames = list(csv.DictReader(stream))
    return NS(engine=engines[0], windows=windows, metadata=metadata, frames=frames,
              frame_path=frame_path, window_path=next(args.output.glob('*_windows.csv')),
              frame_count=len(observations), pipeline=pipeline, capture=capture)


class DualLossBehaviorIntegrationTests(unittest.TestCase):
    def test_generation_churn_and_soft_reset_do_not_hide_long_loss(self):
        engine = BehaviorEngine(seat_roi=OLD_ROI)
        for ms in range(0, 1501, 100):
            engine.reset()
            result = engine.update(analysis(ms, box=None, target_id=None,
                                           generation=ms // 100 + 1), FRAME_SHAPE)
            self.assertEqual(result.seat.seat_roi, OLD_ROI)
            self.assertIsNone(result.seat.invalidation_event)
        engine.reset()
        result = engine.update(analysis(1501, box=None, target_id=None, generation=99), FRAME_SHAPE)
        self.assertIsNone(result.seat.seat_roi)
        self.assertEqual(result.seat.invalidation_count, 1)
        self.assertEqual(result.seat.invalidation_event['source_time_seconds'], 1.501)

    def test_valid_independent_pose_preserves_seat_without_real_box(self):
        engine = BehaviorEngine(seat_roi=OLD_ROI)
        for ms in range(0, 3001, 100):
            result = engine.update(analysis(ms, box=None, has_pose=True), FRAME_SHAPE)
            self.assertEqual(result.seat.seat_roi, OLD_ROI)
            self.assertFalse(result.seat.dual_loss_active)
            self.assertTrue(result.seat.mediapipe_detected)

    def test_invalid_or_uncertain_pose_cannot_preserve_seat(self):
        for changes in ({'confidence': .1}, {'state': 'uncertain'}):
            with self.subTest(changes=changes):
                engine = BehaviorEngine(seat_roi=OLD_ROI)
                for ms in range(0, 1601, 100):
                    result = engine.update(analysis(ms, box=None, has_pose=True, **changes), FRAME_SHAPE)
                self.assertIsNone(result.seat.seat_roi)
                self.assertEqual(result.seat.invalidation_count, 1)

    def test_real_box_alone_breaks_simultaneous_loss(self):
        engine = BehaviorEngine(seat_roi=OLD_ROI)
        for ms in range(0, 3001, 100):
            result = engine.update(analysis(ms, has_pose=False), FRAME_SHAPE)
            self.assertEqual(result.seat.seat_roi, OLD_ROI)
            self.assertFalse(result.seat.dual_loss_active)

    def test_one_current_pose_frame_restarts_continuous_loss(self):
        engine = BehaviorEngine(seat_roi=OLD_ROI)
        for ms in range(0, 2501, 100):
            result = engine.update(analysis(ms, box=None, has_pose=ms == 800), FRAME_SHAPE)
            if ms <= 2400:
                self.assertEqual(result.seat.seat_roi, OLD_ROI)
        self.assertIsNone(result.seat.seat_roi)
        self.assertEqual(result.seat.invalidation_event['loss_start_seconds'], .9)

    def test_source_gap_restarts_loss_observation(self):
        engine = BehaviorEngine(seat_roi=OLD_ROI)
        times = [*range(0, 1001, 100), *range(2000, 3501, 100)]
        for ms in times:
            result = engine.update(analysis(ms, box=None), FRAME_SHAPE)
            self.assertEqual(result.seat.seat_roi, OLD_ROI)
        result = engine.update(analysis(3501, box=None), FRAME_SHAPE)
        self.assertIsNone(result.seat.seat_roi)
        self.assertEqual(result.seat.invalidation_event['loss_start_seconds'], 2.)

    def test_recovery_requires_fresh_ten_seconds_and_no_manual_window(self):
        engine = BehaviorEngine(seat_roi=OLD_ROI)
        for ms in range(0, 1601, 100):
            result = engine.update(analysis(ms, box=None), FRAME_SHAPE)
        self.assertIsNone(result.seat.seat_roi)
        for ms in range(1700, 11700, 100):
            result = engine.update(analysis(ms, box=NEW_ROI, generation=5), FRAME_SHAPE)
            self.assertIsNone(result.seat.seat_roi)
            self.assertEqual(result.seat.manual_remaining_seconds, 0.)
        result = engine.update(analysis(11700, box=NEW_ROI, generation=5), FRAME_SHAPE)
        self.assertEqual(result.seat.seat_roi, NEW_ROI)
        self.assertEqual(result.seat.reference_source, 'automatic')
        self.assertEqual(result.seat.invalidation_count, 1)


class DualLossControllerCsvTests(unittest.TestCase):
    def test_real_controller_records_unselected_cancellation_once_and_recovers(self):
        with TemporaryDirectory() as directory:
            scenario = video_scenario(directory, frame_log=True)
            states = {ms: result.seat for ms, result in scenario.engine.results}
            self.assertEqual(states[1600].seat_roi, OLD_ROI)  # exactly 1.5s loss
            event = states[1700].invalidation_event
            self.assertIsNotNone(event)
            self.assertEqual(event['source_time_seconds'], 1.7)
            self.assertEqual(event['loss_start_seconds'], .1)
            self.assertEqual(event['previous_roi'], list(OLD_ROI))
            self.assertIsNone(states[1700].seat_roi)
            self.assertIsNone(states[12100].seat_roi)
            self.assertEqual(states[12200].seat_roi, NEW_ROI)
            self.assertEqual(states[12200].reference_source, 'automatic')
            frame_events = [json.loads(row['seat_invalidation_event']) for row in scenario.frames
                            if row['seat_invalidation_event']]
            window_events = [event for row in scenario.windows
                             for event in json.loads(row['seat_invalidation_events_json'])]
            self.assertEqual(frame_events, [event])
            self.assertEqual(window_events, [event])
            owners = [row for row in scenario.windows if json.loads(row['seat_invalidation_events_json'])]
            self.assertEqual(len(owners), 1)
            self.assertEqual(owners[0]['target_id'], '')
            self.assertEqual(owners[0]['unselected'], 'True')
            self.assertEqual(len(scenario.metadata['seat_invalidations']), 1)
            saved = scenario.metadata['seat_invalidations'][0]
            self.assertIsNone(saved['target_id'])
            self.assertEqual({key: saved[key] for key in event}, event)
            audit = verify_windows(scenario.frame_path, scenario.window_path)
            self.assertEqual(audit['status'], 'passed', audit)
            self.assertEqual(audit['checked_frame_rows'], scenario.frame_count)
            self.assertIn('seat_invalidation_events_json', audit['compared_fields'])
            scenario.capture.release.assert_called_once()
            scenario.pipeline.close.assert_called_once()

    def test_default_main_csv_keeps_event_when_frame_log_disabled(self):
        with TemporaryDirectory() as directory:
            scenario = video_scenario(directory, frame_log=False)
            events = [event for row in scenario.windows
                      for event in json.loads(row['seat_invalidation_events_json'])]
            self.assertEqual(len(events), 1)
            self.assertEqual(events[0]['source_time_seconds'], 1.7)
            self.assertEqual(len(scenario.metadata['seat_invalidations']), 1)
            self.assertIsNone(scenario.metadata['files']['frames'])


if __name__ == '__main__':
    unittest.main()
