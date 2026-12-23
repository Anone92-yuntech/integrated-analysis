import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from attention_engine import AttentionAnalyzer
from posture_detection import PostureResult, ToyBoardRestDetector
from tracking_pipeline import FrameAnalysis, PipelineConfig


SMALL = (20, 60, 40, 90)
BOARD = (5, 120, 205, 180)
NEAR = PostureResult('normal', 'head_at_or_above_baseline', head_drop_ratio=1,
                     baseline_head_y=50, baseline_shoulder_width=60)
UPRIGHT = PostureResult('normal', 'head_at_or_above_baseline', head_drop_ratio=0,
                        baseline_head_y=50, baseline_shoulder_width=60)


class ToyBoardRestTests(unittest.TestCase):
    def setUp(self):
        self.detector = ToyBoardRestDetector(tolerance=.35, hold_seconds=1, max_gap_seconds=.25)

    def update(self, time, boxes=(), posture=NEAR, target=1, trusted=True):
        return self.detector.update(time, boxes, posture, identity_key=(target, 1), trusted=trusted)

    def test_toy_confidence_is_sent_to_inference(self):
        frame = np.zeros((300, 300, 3), dtype=np.uint8)
        for confidence, options in ((None, {'verbose': False}), (0.44, {'verbose': False, 'conf': 0.44})):
            with self.subTest(confidence=confidence):
                pipeline = Mock(config=PipelineConfig())
                pipeline.process.return_value = FrameAnalysis([], None, None, 'waiting', 'waiting', {}, 0)
                model = Mock(return_value=[])
                with AttentionAnalyzer(model, pipeline, 30, parallel_inference=True,
                                       toy_confidence=confidence) as analyzer:
                    analyzer.process(frame, 0)
                model.assert_called_once_with(frame, **options)

    def test_use_largest_current_basic_then_hold_most_recent_through_missing_frames(self):
        self.assertEqual(self.update(0).detail, 'toy_board_not_detected')
        self.assertEqual(self.update(250, [(8, 8, 8, 10)]).detail, 'toy_board_not_detected')
        self.update(300, [SMALL, BOARD], posture=None, target=None, trusted=False)
        self.assertEqual(self.update(400).state, 'candidate')
        self.assertEqual(self.detector.reference, {
            'box': list(BOARD), 'top_y': BOARD[1], 'class': 'basic', 'last_detection_ms': 300})
        for timestamp in [*range(500, 1400, 100), 1399]:
            self.assertEqual(self.update(timestamp).state, 'candidate')
        self.assertEqual(self.update(1400).detail, 'head_near_toy_board_confirmed')
        self.assertEqual(self.update(1500, [SMALL]).state, 'normal')
        self.assertEqual(self.detector.box, SMALL)
        self.assertEqual(self.update(1600).state, 'normal')
        self.assertEqual(self.update(1700, [BOARD], posture=UPRIGHT).state, 'normal')

    def test_identity_lost_head_or_time_gap_restarts_hold_but_keeps_board(self):
        self.update(3300, [BOARD])
        self.assertEqual(self.update(3500).held_seconds, .2)
        self.assertEqual(self.update(3600, target=2).held_seconds, 0)
        self.assertEqual(self.update(3700, trusted=False).state, 'unknown')
        self.assertEqual(self.update(3800).held_seconds, 0)
        self.assertEqual(self.update(4100).held_seconds, 0)
        self.detector.reset_observations()
        self.assertEqual(self.update(4200).held_seconds, 0)
        self.assertEqual(self.detector.box, BOARD)

    def test_only_basic_updates_the_board_and_other_classes_remain_toys(self):
        def detection(bounds, category):
            return SimpleNamespace(xyxy=np.array([bounds]), cls=np.array([category]))

        names = {0: 'toy', 1: 'basic', 2: 'toy3D', 3: 'basic3D'}
        distractors = [detection((0, 0, 250, 280), category) for category in (0, 2, 3)]
        for parallel in (False, True):
            with self.subTest(parallel=parallel):
                pipeline = Mock(config=PipelineConfig(posture_use_toy_board=True))
                pipeline.process.return_value = FrameAnalysis([], None, None, 'waiting', 'waiting', {}, 0)
                toy_model = Mock(side_effect=[
                    [SimpleNamespace(boxes=distractors, names=names)],
                    [SimpleNamespace(boxes=[*distractors, detection(BOARD, 1)], names=names)],
                    [SimpleNamespace(boxes=distractors, names=names)],
                    [SimpleNamespace(boxes=[detection(SMALL, 1)], names=names)],
                ])
                frame = np.zeros((300, 300, 3), dtype=np.uint8)
                with AttentionAnalyzer(toy_model, pipeline, 30, parallel_inference=parallel) as analyzer:
                    first = analyzer.process(frame, 0)
                    self.assertEqual(len(first.toy_boxes), 3)
                    self.assertIsNone(first.table_rest_board)
                    second = analyzer.process(frame, 33)
                    self.assertEqual(len(second.toy_boxes), 4)
                    self.assertEqual(second.table_rest_board, BOARD)
                    self.assertFalse(second.table_rest_board_historical)
                    third = analyzer.process(frame, 67)
                    self.assertEqual(third.table_rest_board, BOARD)
                    self.assertTrue(third.table_rest_board_historical)
                    fourth = analyzer.process(frame, 100)
                    self.assertEqual(fourth.table_rest_board, SMALL)
                    self.assertEqual(analyzer.toy_board_rest.reference['last_detection_ms'], 100)
