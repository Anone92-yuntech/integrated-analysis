"""GUI controls and headless orchestration without windows or neural models."""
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
from seat_detection import SeatConfig, SeatResult
from tracking_pipeline import PipelineConfig
from window_log import WindowLog


class Capture:
    def __init__(self, count=3):
        self.frames = [np.zeros((80, 120, 3), dtype=np.uint8) for _ in range(count)]
        self.index = 0
        self.release = Mock()

    def isOpened(self):
        return True

    def get(self, prop):
        if prop == app.cv2.CAP_PROP_FPS:
            return 30.0
        if prop == app.cv2.CAP_PROP_FRAME_COUNT:
            return len(self.frames)
        if prop == app.cv2.CAP_PROP_POS_MSEC:
            return max(0, self.index - 1) * 1000 / 30
        return 0

    def read(self):
        if self.index == len(self.frames):
            return False, None
        result = self.frames[self.index]
        self.index += 1
        return True, result


class Analyzer:
    def __init__(self, pipeline):
        self.pipeline = pipeline
        self.process = Mock(side_effect=self._process)
        self.select_target = Mock(side_effect=self._select)
        self.target_id = None
        self.close = Mock(side_effect=pipeline.close)

    def _select(self, track_id):
        self.target_id = track_id
        return track_id

    def _process(self, frame, timestamp, frame_index):
        tracking = NS(target_id=self.target_id, selection_generation=1,
                      timestamp_ms=timestamp, state='locked', pose=None,
                      tracks=[NS(track_id=7, observed=True)])
        return NS(tracking=tracking, playing=True, detail='test_toy',
                  toy_boxes=[], hand_boxes=[])


class IntegratedAppTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def gui(self, keys, analyzer=None, engine=None, roi=(0, 0, 0, 0)):
        analyzer = analyzer or Mock()
        engine = engine or BehaviorEngine()
        controls = []
        render = Mock(return_value=np.zeros((1080, 1920, 3), dtype=np.uint8))
        with patch.object(app.cv2, 'imshow') as imshow, \
                patch.object(app.cv2, 'waitKey', side_effect=keys), \
                patch.object(app, 'window_visible', return_value=True), \
                patch.object(app.cv2, 'selectROI', return_value=roi) as select, \
                patch.object(app.cv2, 'destroyWindow'):
            action = app.interact(render, analyzer, engine, 1250, (480, 640, 3), controls, 1)
        return action, controls, analyzer, engine, render, imshow, select

    def test_roi_maps_letterboxed_image_and_rejects_sidebar(self):
        for shape in [(480, 640, 3), (1080, 1920, 3), (1000, 500, 3)]:
            with self.subTest(shape=shape):
                width, height, left, top = app.display.display_geometry(shape)
                actual = app.display_roi_to_source((left, top, width, height), shape)
                np.testing.assert_allclose(actual, (0, 0, shape[1], shape[0]))
                self.assertIsNone(app.display_roi_to_source((1501, 10, 100, 100), shape))
                self.assertIsNone(app.display_roi_to_source((left, top, 0, 100), shape))

    def test_pause_cancel_and_manual_roi_keep_the_same_source_time(self):
        action, controls, analyzer, engine, render, _, select = self.gui(
            [ord(' '), ord('c'), ord('s'), ord(' '), -1], roi=(300, 200, 600, 600))
        self.assertEqual(action, 'continue')
        self.assertEqual([item['action'] for item in controls], ['cancel_seat', 'manual_seat'])
        self.assertEqual([item['time_seconds'] for item in controls], [1.25, 1.25])
        self.assertTrue(engine.seat.baseline_ready)
        select.assert_called_once()
        analyzer.process.assert_not_called()
        self.assertTrue(any(call.args[1] for call in render.call_args_list))

    def test_manual_roi_cancel_does_not_set_a_seat(self):
        action, controls, _, engine, _, _, _ = self.gui([ord('c'), ord('s'), -1])
        self.assertEqual(action, 'continue')
        self.assertEqual([item['action'] for item in controls], ['cancel_seat'])
        self.assertFalse(engine.seat.baseline_ready)
        self.assertTrue(engine.seat.manual_available(1250))

    def test_id_editing_selects_exact_id_and_resets_behavior_once(self):
        analyzer, engine = Mock(), Mock()
        analyzer.select_target.return_value = 13
        action, controls, *_ = self.gui(
            [ord('i'), ord('1'), ord('2'), 8, ord('3'), 13, -1], analyzer, engine)
        self.assertEqual(action, 'continue')
        analyzer.select_target.assert_called_once_with(13)
        engine.reset.assert_called_once()
        self.assertEqual(controls, [{'time_seconds': 1.25, 'action': 'select_id', 'id': 13}])

    def test_empty_id_and_escape_cancel_do_not_reset_selection(self):
        action, controls, analyzer, engine, *_ = self.gui([ord('i'), 13, 27, -1])
        self.assertEqual(action, 'continue')
        self.assertFalse(controls)
        analyzer.select_target.assert_not_called()
        self.assertFalse(engine.seat.baseline_ready)

    def test_unknown_id_keeps_input_until_cancel(self):
        analyzer = Mock()
        analyzer.select_target.side_effect = ValueError('ID is not currently observed')
        action, controls, *_ = self.gui([ord('i'), ord('9'), 13, 27, -1], analyzer)
        self.assertEqual(action, 'continue')
        self.assertFalse(controls)
        analyzer.select_target.assert_called_once_with(9)

    def test_quit_and_next_work_from_pause(self):
        self.assertEqual(self.gui([ord(' '), ord('q')])[0], 'quit')
        self.assertEqual(self.gui([ord(' '), ord('n')])[0], 'next')

    def test_cli_settings_and_explicit_overrides(self):
        settings = self.root / 'settings.json'
        settings.write_text(json.dumps({'headless': True, 'target_id': 7, 'max_frames': 10}), encoding='utf-8')
        args = app.parse_args(['--settings', str(settings), '--max-frames', '2'])
        self.assertTrue(args.headless)
        self.assertEqual(args.target_id, 7)
        self.assertEqual(args.max_frames, 2)
        for options in [['--target-id', '0'], ['--max-frames', '0'], ['--start-seconds', 'nan']]:
            with self.subTest(options=options), patch('sys.stderr'), self.assertRaises(SystemExit):
                app.parse_args(['--settings', str(settings), *options])

    def test_detector_backend_defaults_and_settings_overrides(self):
        defaults = app.build_parser().parse_args([])
        self.assertEqual((defaults.detector_backend, defaults.detector_device), ('auto', 'auto'))
        settings = self.root / 'detector.json'
        settings.write_text(json.dumps({'detector_backend': 'onnxruntime',
                                        'detector_device': 'cuda'}), encoding='utf-8')
        args = app.parse_args(['--settings', str(settings)])
        self.assertEqual((args.detector_backend, args.detector_device), ('onnxruntime', 'cuda'))
        args = app.parse_args(['--settings', str(settings), '--detector-backend', 'opencv',
                               '--detector-device', 'cpu'])
        self.assertEqual((args.detector_backend, args.detector_device), ('opencv', 'cpu'))
        settings.write_text(json.dumps({'detector_backend': 'invalid'}), encoding='utf-8')
        with patch('sys.stderr'), self.assertRaises(SystemExit):
            app.parse_args(['--settings', str(settings)])

    def scenario(self, *, count=3, frame_log=True, export=False, target_id=7):
        args = app.build_parser().parse_args([])
        args.output = self.root / 'logs'
        args.headless, args.frame_log, args.export_video = True, frame_log, export
        args.target_id, args.max_frames = target_id, count
        for name in ('toy_model', 'emotion_model', 'pose_model', 'detector_model'):
            model_path = self.root / name
            model_path.write_bytes(b'model fixture')
            setattr(args, name, model_path)
        capture = Capture(count)
        pipeline = NS(close=Mock())
        analyzer = Analyzer(pipeline)
        seat = NS(seat_roi=None)
        behavior = NS(seat=seat, reset=Mock())
        behavior.update = Mock(side_effect=lambda analysis, shape, *, toy_trigger=None, mediapipe_detected=None: NS(
            statuses=dict.fromkeys(app.BODY_FIELDS, 'normal'),
            seat=SeatResult('calibrating', 'test_seat', calibration_seconds=analysis.timestamp_ms/1000,
                            calibration_samples=1)))
        emotion = NS(device='cpu', process=Mock(return_value=NS(
            label=0, probability=.2, detail='neutral', face_bbox=None)))
        detector, toy = NS(provenance={'test': True}), NS(names={0: 'toy'})
        stack = ExitStack()
        self.addCleanup(stack.close)
        for name, value in [('TrackingPipeline', Mock(return_value=pipeline)),
                            ('AttentionAnalyzer', Mock(return_value=analyzer)),
                            ('BehaviorEngine', Mock(return_value=behavior)),
                            ('render_preview', Mock(return_value=np.zeros((1080, 1920, 3), dtype=np.uint8)))]:
            stack.enter_context(patch.object(app, name, value))
        stack.enter_context(patch.object(app.cv2, 'VideoCapture', return_value=capture))
        stack.enter_context(patch.object(app.cv2, 'imshow'))
        stack.enter_context(patch.object(app.cv2, 'waitKey', side_effect=AssertionError('headless called waitKey')))
        writer = Mock()
        writer.isOpened.return_value = True
        stack.enter_context(patch.object(app.cv2, 'VideoWriter', return_value=writer))
        stack.enter_context(patch('builtins.print'))
        run = lambda: app.play_video(self.root / 'fixture.mp4', detector, toy, emotion,
                                    args, PipelineConfig(), SeatConfig(baseline_seconds=3, max_displacement_ratio=.2))
        return NS(args=args, capture=capture, pipeline=pipeline, analyzer=analyzer,
                  behavior=behavior, emotion=emotion, writer=writer, run=run)

    def read_metadata(self):
        return json.loads(next((self.root/'logs').glob('*_metadata.json')).read_text(encoding='utf-8'))

    def test_frame_csv_keeps_coverage_separate_from_iou(self):
        scenario = self.scenario()
        scenario.behavior.update.side_effect = lambda *args, **kwargs: NS(
            statuses=dict.fromkeys(app.BODY_FIELDS, 'normal'),
            seat=SeatResult('seated', 'observed_box_inside_seat', iou=.25, coverage=.5))
        self.assertTrue(scenario.run())
        with next((self.root/'logs').glob('*_frames.csv')).open(encoding='utf-8-sig', newline='') as stream:
            row = list(csv.DictReader(stream))[1]
        self.assertEqual(float(row['seat_coverage']), .5)
        self.assertEqual(float(row['seat_iou']), .25)
        metadata = self.read_metadata()
        self.assertEqual(metadata['schema_version'], 6)
        self.assertEqual(metadata['execution']['landmark_backend'], 'shared_pose')
        self.assertEqual(metadata['seat']['coverage_threshold'], .5)
        self.assertIn('intersection(person box, seat ROI) / seat ROI area', metadata['seat_rule'])

    def test_4k_input_is_resized_before_every_analysis_stage_and_recorded(self):
        scenario = self.scenario()
        scenario.capture.frames = [np.zeros((2160,3840,3),dtype=np.uint8)]*3
        self.assertTrue(scenario.run())
        for call in scenario.analyzer.process.call_args_list:
            self.assertEqual(call.args[0].shape,(1080,1920,3))
        for call in scenario.emotion.process.call_args_list:
            self.assertEqual(call.args[0].shape,(1080,1920,3))
        for call in scenario.behavior.update.call_args_list:
            self.assertEqual(call.args[1],(1080,1920,3))
        metadata=self.read_metadata()
        self.assertEqual(metadata['input_geometry']['source_size'],[3840,2160])
        self.assertEqual(metadata['input_geometry']['processing_size'],[1920,1080])
        self.assertEqual(metadata['input_geometry']['source_to_processing_scale'],[.5,.5])
        self.assertEqual(metadata['source_fps'],30)
        self.assertEqual(metadata['frames'],3)

    def test_partial_posture_diagnostics_are_exported_per_frame(self):
        scenario=self.scenario()
        process=scenario.analyzer._process
        def analyze(*args):
            result=process(*args)
            result.tracking.posture=NS(detail='holding_posture',head_landmark_index=7)
            result.tracking.posture_partial_pose=True
            return result
        scenario.analyzer.process.side_effect=analyze
        self.assertTrue(scenario.run())
        with next((self.root/'logs').glob('*_frames.csv')).open(encoding='utf-8-sig',newline='') as stream:
            row=list(csv.DictReader(stream))[1]
        self.assertEqual(row['table_rest_detail'],'holding_posture')
        self.assertEqual(row['table_rest_head_index'],'7')
        self.assertEqual(row['table_rest_partial_pose'],'1')

    def test_headless_counts_fresh_frames_and_source_identity_once(self):
        scenario = self.scenario()
        self.assertTrue(scenario.run())
        self.assertEqual(scenario.analyzer.process.call_count, 3)
        self.assertEqual(scenario.emotion.process.call_count, 3)
        self.assertEqual(scenario.behavior.update.call_count, 3)
        scenario.analyzer.select_target.assert_called_once_with(7)
        scenario.capture.release.assert_called_once()
        scenario.pipeline.close.assert_called_once()
        metadata = self.read_metadata()
        self.assertEqual(metadata['frames'], 3)
        self.assertEqual(metadata['counts']['emotion_0'], 3)
        self.assertEqual(metadata['end_reason'], 'max_frames')
        self.assertEqual(metadata['toy_model_names'], {'0': 'toy'})
        self.assertIn('1 continuous', metadata['seat_rule'])
        self.assertIn('<=0.2', metadata['seat_rule'])
        with next((self.root/'logs').glob('*_frames.csv')).open(encoding='utf-8-sig', newline='') as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([row['target_id'] for row in rows], ['', '7', '7'])
        self.assertEqual([int(row['frame_index']) for row in rows], [0, 1, 2])
        self.assertEqual(rows[0]['seat_calibration_samples'], '1')
        self.assertEqual(rows[0]['seat_detail'], 'test_seat')

    def test_toy_contact_evidence_is_forwarded_once_per_fresh_frame(self):
        scenario = self.scenario()
        process = scenario.analyzer._process
        evidence = iter((True, False, None))

        def analyze(*args):
            result = process(*args)
            result.playing = next(evidence)
            return result

        scenario.analyzer.process.side_effect = analyze
        self.assertTrue(scenario.run())
        calls = scenario.behavior.update.call_args_list
        self.assertEqual([call.kwargs['toy_trigger'] for call in calls], [True, False, None])
        with next((self.root/'logs').glob('*_frames.csv')).open(encoding='utf-8-sig', newline='') as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([row['toy_trigger'] for row in rows], ['1', '0', ''])
        self.assertEqual([row['seat_no_toy_seconds'] for row in rows], ['0.0'] * 3)
        metadata = self.read_metadata()
        self.assertEqual(metadata['seat']['departure_seconds'], 1)
        self.assertIn('toy/pose cues do not gate departure', metadata['seat_rule'])

    def test_seat_no_toy_setting_can_be_overridden_by_cli(self):
        settings = self.root / 'seat_contact.json'
        settings.write_text(json.dumps({'seat_no_toy_seconds': 4}), encoding='utf-8')
        self.assertEqual(app.parse_args(['--settings', str(settings)]).seat_no_toy_seconds, 4)
        self.assertEqual(app.parse_args(['--settings', str(settings), '--seat-no-toy-seconds', '3']).seat_no_toy_seconds, 3)

    def test_seat_reselection_setting_defaults_and_cli_override(self):
        args = app.build_parser().parse_args([])
        self.assertEqual((args.seat_reselect_iou_min, args.seat_reselect_iou_max,
                          args.seat_reselect_seconds, args.seat_reselect_average_seconds),
                         (.5, .7, 5, 10))
        settings = self.root / 'seat_reselection.json'
        settings.write_text(json.dumps({'seat_reselect_seconds': 20}), encoding='utf-8')
        self.assertEqual(app.parse_args(['--settings', str(settings)]).seat_reselect_seconds, 20)
        self.assertEqual(app.parse_args(['--settings', str(settings),
                                        '--seat-reselect-seconds', '10']).seat_reselect_seconds, 10)

    def test_motion_settings_reach_effective_config_and_cli_wins(self):
        settings = self.root / 'motion_settings.json'
        settings.write_text(json.dumps({'head_calibration_seconds': .7,
            'shake_threshold': .18, 'wave_min_amplitude': .08,
            'wave_max_segment_seconds': .22, 'wave_horizontal_vertical_ratio': 2}), encoding='utf-8')
        args = app.parse_args(['--settings', str(settings), '--shake-threshold', '.16'])
        config = app.build_motion_config(args)
        self.assertEqual(config.head_calibration_seconds, .7)
        self.assertEqual(config.shake_threshold, .16)
        self.assertEqual(config.wave_min_amplitude, .08)
        self.assertEqual(config.wave_max_segment_seconds, .22)
        self.assertEqual(config.wave_horizontal_vertical_ratio, 2)

    def test_seat_tracking_loss_setting_and_override(self):
        self.assertEqual(app.build_parser().parse_args([]).seat_tracking_loss_seconds, 1.5)
        settings = self.root / 'tracking_loss_settings.json'
        settings.write_text(json.dumps({'seat_tracking_loss_seconds': 2}), encoding='utf-8')
        self.assertEqual(app.parse_args(['--settings', str(settings)]).seat_tracking_loss_seconds, 2)
        args = app.parse_args(['--settings', str(settings), '--seat-tracking-loss-seconds', '1.5'])
        self.assertEqual(args.seat_tracking_loss_seconds, 1.5)

    def test_confirmed_departure_event_is_in_default_csv_and_metadata(self):
        scenario = self.scenario(frame_log=False)
        event = {'source_time_seconds': .033, 'condition_start_seconds': 0,
                 'iou': .2, 'seat_roi': [1, 2, 3, 4], 'reference_version': 1}

        def update(analysis, shape, **kwargs):
            return NS(statuses=dict.fromkeys(app.BODY_FIELDS, 'normal'),
                      seat=SeatResult('away', 'fixture', departure_event=(event
                          if analysis.timestamp_ms == 33 else None)))

        scenario.behavior.update.side_effect = update
        self.assertTrue(scenario.run())
        metadata = self.read_metadata()
        self.assertEqual(len(metadata['seat_departures']), 1)
        self.assertEqual(metadata['seat_departures'][0]['source_time_seconds'], .033)
        with next((self.root/'logs').glob('*_windows.csv')).open(encoding='utf-8-sig', newline='') as stream:
            rows = list(csv.DictReader(stream))
        selected = next(row for row in rows if row['target_id'] == '7')
        self.assertEqual(json.loads(selected['seat_departure_events_json']), [event])
        self.assertEqual(selected['seat_leave'], '0')  # exact event survives independently of five-active-frame summary

    def test_seat_reselection_event_is_preserved_without_frame_log(self):
        scenario = self.scenario(frame_log=False)
        capture_get = scenario.capture.get
        scenario.capture.get = lambda prop: (capture_get(prop) + 14967
                                             if prop == app.cv2.CAP_PROP_POS_MSEC else capture_get(prop))
        event = {'source_time_seconds': 15, 'previous_roi': [100, 100, 200, 300],
                 'new_roi': [110, 100, 210, 300], 'previous_iou': .6, 'new_iou': 1.0,
                 'band_seconds': 15, 'average_start_exclusive_seconds': 5,
                 'average_end_inclusive_seconds': 15, 'sample_count': 300}

        def update(analysis, shape, *, toy_trigger, mediapipe_detected):
            return NS(statuses=dict.fromkeys(app.BODY_FIELDS, 'normal'),
                      seat=SeatResult('seated', 'fixture', reference_version=2,
                          reselection_count=1,
                          reselection_event=event if analysis.timestamp_ms == 15000 else None))

        scenario.behavior.update.side_effect = update
        self.assertTrue(scenario.run())
        metadata = self.read_metadata()
        self.assertEqual(len(metadata['seat_reselections']), 1)
        saved = metadata['seat_reselections'][0]
        self.assertEqual(saved['previous_roi'], event['previous_roi'])
        self.assertEqual(saved['new_roi'], event['new_roi'])
        self.assertEqual(saved['target_id'], 7)
        self.assertEqual(saved['selection_generation'], 1)
        self.assertEqual(saved['reference_version'], 2)
        self.assertEqual(saved['sample_count'], 300)
        self.assertIsNone(metadata['files']['frames'])

    def test_target_mediapipe_pose_detection_is_forwarded_independently_of_toy(self):
        scenario = self.scenario()
        process = scenario.analyzer._process
        sources = iter(((object(), 'locked'), (None, 'locked'), (object(), 'uncertain')))

        def analyze(*args):
            result = process(*args)
            result.tracking.pose, result.tracking.state = next(sources)
            return result

        scenario.analyzer.process.side_effect = analyze
        self.assertTrue(scenario.run())
        calls = scenario.behavior.update.call_args_list
        self.assertEqual([call.kwargs['mediapipe_detected'] for call in calls], [True, False, False])
        self.assertEqual([call.kwargs['toy_trigger'] for call in calls], [True, True, True])

    def test_metadata_preparation_failure_releases_capture(self):
        scenario = self.scenario()
        with patch.object(app, 'sha256', side_effect=OSError('hash failure')):
            with self.assertRaisesRegex(OSError, 'hash failure'):
                scenario.run()
        scenario.capture.release.assert_called_once()
        self.assertEqual(self.read_metadata()['end_reason'], 'error')

    def test_analyzer_constructor_failure_closes_unowned_pipeline(self):
        scenario = self.scenario()
        with patch.object(app, 'AttentionAnalyzer', side_effect=RuntimeError('analyzer startup')):
            with self.assertRaisesRegex(RuntimeError, 'analyzer startup'):
                scenario.run()
        scenario.pipeline.close.assert_called_once()
        scenario.capture.release.assert_called_once()

    def test_cleanup_failures_do_not_hide_inference_error_or_skip_resources(self):
        scenario = self.scenario(count=2, export=True)
        scenario.emotion.process.side_effect = [NS(label=0, probability=.2, detail='ok', face_bbox=None),
                                                ValueError('primary inference failure')]
        scenario.analyzer.close.side_effect = RuntimeError('analyzer close failure')
        scenario.capture.release.side_effect = RuntimeError('capture release failure')
        scenario.writer.release.side_effect = RuntimeError('writer release failure')
        loggers = []

        class FailingFinish(WindowLog):
            def __init__(self, stream, **options):
                super().__init__(stream, **options)
                loggers.append(self)

            def finish(self, **options):
                super().finish(**options)
                raise RuntimeError('finish failure')

        with patch.object(app, 'WindowLog', FailingFinish):
            with self.assertRaisesRegex(ValueError, 'primary inference failure'):
                scenario.run()
        scenario.pipeline.close.assert_called_once()
        scenario.capture.release.assert_called_once()
        scenario.writer.release.assert_called_once()
        self.assertTrue(loggers[0].stream.closed)
        metadata = self.read_metadata()
        self.assertIn('primary inference failure', metadata['error'])
        self.assertEqual({item['operation'] for item in metadata['cleanup_errors']},
                         {'finish_windows', 'close_analyzer', 'release_capture', 'release_writer'})
        # All CSV files are closed and can be opened exclusively on Windows.
        for path in (self.root/'logs').glob('*.csv'):
            with path.open('a', encoding='utf-8'):
                pass

    def test_cleanup_failure_after_success_is_reported(self):
        scenario = self.scenario()
        scenario.analyzer.close.side_effect = RuntimeError('close failure')
        with self.assertRaisesRegex(RuntimeError, 'close failure'):
            scenario.run()
        scenario.pipeline.close.assert_called_once()
        scenario.capture.release.assert_called_once()
        self.assertEqual(self.read_metadata()['end_reason'], 'error')

    def test_metadata_write_failure_does_not_replace_primary_error(self):
        scenario = self.scenario()
        scenario.emotion.process.side_effect = ValueError('inference failed')
        with patch.object(app, 'save_json', side_effect=OSError('metadata unavailable')):
            with self.assertRaisesRegex(ValueError, 'inference failed'):
                scenario.run()
        scenario.capture.release.assert_called_once()


if __name__ == '__main__':
    unittest.main()
