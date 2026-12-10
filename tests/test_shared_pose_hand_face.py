"""Reuse actual accepted normalized pose; no duplicate body model or stale crop."""
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch
import unittest

import mediapipe as mp
import numpy as np
from mediapipe.framework import calculator_pb2
from mediapipe.framework.formats import landmark_pb2
from mediapipe.python._framework_bindings import validated_graph_config

from attention_engine import AttentionAnalyzer
from shared_pose_hand_face import build_graph_config, pose_proto, SharedPoseHandFace, HandFaceResult
from target_selection import TrackObservation, map_pose_to_original, crop_person
from tracking_pipeline import FrameAnalysis
import tests.test_pipeline as pipeline_fixtures


def native_pose():
    points=[NS(x=.5,y=.2,z=-.1,visibility=.95,presence=.96) for _ in range(33)]
    points[11].x,points[11].y=.3,.5
    points[12].x,points[12].y=.7,.5
    return points


class SharedGraphTests(unittest.TestCase):
    def test_only_hand_and_face_nodes_remain_with_external_pose_input(self):
        graph=build_graph_config()
        self.assertEqual(len(graph.node),3)
        self.assertNotIn('PoseLandmarkCpu',[node.calculator for node in graph.node])
        self.assertIn('POSE_LANDMARKS:pose_landmarks',graph.input_stream)
        self.assertIn('HandLandmarksLeftAndRightCpu',[node.calculator for node in graph.node])
        self.assertIn('FaceLandmarksFromPoseCpu',[node.calculator for node in graph.node])
        self.assertEqual(list(graph.input_side_packet),['REFINE_FACE_LANDMARKS:refine_face_landmarks'])

    def test_expanded_graph_has_hand_face_models_and_no_body_model(self):
        graph=validated_graph_config.ValidatedGraphConfig()
        graph.initialize(graph_config=build_graph_config())
        config=calculator_pb2.CalculatorGraphConfig.FromString(graph.binary_config)
        text=str(config).lower()
        self.assertIn('face_landmark',text)
        self.assertIn('hand_landmark',text)
        self.assertNotIn('pose_landmark_lite.tflite',text)
        self.assertNotIn('pose_landmark_full.tflite',text)
        self.assertNotIn('pose_detection.tflite',text)
        self.assertFalse(any('poselandmarkcpu__' in node.name for node in config.node))

    def test_proto_preserves_real_depth_visibility_presence_and_does_not_mutate(self):
        raw=native_pose()
        result=pose_proto(raw)
        self.assertAlmostEqual(result.landmark[0].z,-.1)
        self.assertAlmostEqual(result.landmark[0].visibility,.95)
        self.assertAlmostEqual(result.landmark[0].presence,.96)
        result.landmark[0].x=.8
        self.assertEqual(raw[0].x,.5)

    def test_missing_or_nonfinite_fields_never_become_fabricated_pose(self):
        for field,value in (('z',float('nan')),('presence',float('nan')),('visibility',1.1)):
            with self.subTest(field=field):
                raw=native_pose();setattr(raw[0],field,value)
                with self.assertRaises(ValueError):pose_proto(raw)
        with self.assertRaises(ValueError):pose_proto(None)
        with self.assertRaises(ValueError):pose_proto(native_pose()[:32])
        raw=native_pose();del raw[0].z
        with self.assertRaises(ValueError):pose_proto(raw)

    def test_blank_image_runs_existing_hand_face_assets_without_pose(self):
        # Local bundled models only. Holistic body construction must never run.
        with patch.object(mp.solutions.holistic,'Holistic',side_effect=AssertionError('duplicate body model')):
            graph=SharedPoseHandFace()
            try:
                result=graph.process(np.zeros((400,400,3),np.uint8),native_pose())
                self.assertIsNone(result.face_landmarks)
                self.assertIsNone(result.left_hand_landmarks)
                self.assertEqual(len(result.pose_landmarks.landmark),33)
            finally:graph.close()
            graph.close()
            with self.assertRaisesRegex(RuntimeError,'closed'):
                graph.process(np.zeros((10,10,3),np.uint8),native_pose())


class SharedAnalyzerTests(unittest.TestCase):
    def setUp(self):
        self.frame=np.zeros((480,640,3),np.uint8)
        self.track=TrackObservation(7,np.array([100.,100.,300.,400.]),True,20,0,0)
        _,rect=crop_person(self.frame,self.track.bbox,.08)
        self.raw=native_pose()
        self.tracking=FrameAnalysis([self.track],7,map_pose_to_original(self.raw,rect),
                                   'locked','fixture',{},0,selection_generation=1,
                                   pose_landmarks=self.raw,pose_crop_rect=rect)
        self.pipeline=NS(config=NS(crop_padding=.08,landmark_confidence=.7),
                         process=Mock(side_effect=lambda *a,**kw:self.tracking),close=Mock())
        self.instances=[]
        owner=self
        self.no_hands=False
        def factory(**options):
            instance=NS(close=Mock(),calls=[])
            def process(rgb,raw):
                instance.calls.append((rgb.shape,raw))
                hand=landmark_pb2.NormalizedLandmarkList()
                for i in range(21):hand.landmark.add(x=.45+i*.005,y=.7+i*.005)
                face=landmark_pb2.NormalizedLandmarkList()
                for i in range(478):face.landmark.add(x=.45+(i%20)*.005,y=.15+(i//20)*.004)
                return HandFaceResult(pose_proto(raw),None if owner.no_hands else hand,None,face)
            instance.process=process
            self.instances.append(instance)
            return instance
        self.factory=Mock(side_effect=factory)
        left,top,width,height=rect
        center=(left+.5*width,top+.75*height)
        self.toy=Mock(return_value=[NS(boxes=[NS(xyxy=np.array([[center[0]-5,center[1]-5,center[0]+5,center[1]+5]]))])])
        self.analyzer=AttentionAnalyzer(self.toy,self.pipeline,30,hand_face_factory=self.factory)
        self.addCleanup(self.analyzer.close)

    def test_accepted_pose_is_reused_without_independent_shoulder_inference(self):
        with patch.object(self.analyzer,'_shoulders_match',side_effect=AssertionError('duplicate inference check')):
            result=self.analyzer.process(self.frame,0,0)
        self.assertTrue(result.playing)
        self.assertIs(self.instances[0].calls[0][1],self.raw)
        self.assertIsNotNone(result.holistic.face_landmarks)
        self.assertEqual(self.factory.call_args.kwargs,{'refine_face_landmarks':True})

    def test_missing_native_pose_is_unknown_even_with_mapped_geometry(self):
        self.tracking.pose_landmarks=None
        result=self.analyzer.process(self.frame,0)
        self.assertEqual(result.detail,'shared_pose_input_unavailable')
        self.assertIsNone(result.holistic)
        self.factory.assert_not_called()

    def test_crop_mismatch_does_not_reinterpret_old_pose_coordinates(self):
        self.tracking.pose_crop_rect=(0,0,1,1)
        result=self.analyzer.process(self.frame,0)
        self.assertEqual(result.detail,'shared_pose_input_unavailable')
        self.assertIsNone(result.playing)
        self.factory.assert_not_called()

    def test_identity_uncertainty_blocks_shared_hand_face_work(self):
        self.tracking.state='uncertain'
        result=self.analyzer.process(self.frame,0)
        self.assertIsNone(result.playing)
        self.factory.assert_not_called()

    def test_generation_switch_closes_hand_face_history(self):
        self.analyzer.process(self.frame,0)
        old=self.instances[0]
        self.tracking.selection_generation+=1
        self.analyzer.process(self.frame,100)
        old.close.assert_called_once()
        self.assertEqual(len(self.instances),2)

    def test_missing_hands_preserve_current_face_and_pose(self):
        self.no_hands=True
        result=self.analyzer.process(self.frame,0)
        self.assertIsNone(result.playing)
        self.assertIsNotNone(result.holistic.face_landmarks)
        self.assertIsNotNone(result.holistic.pose_landmarks)

    def test_invalid_hands_preserve_independently_usable_face(self):
        with patch('attention_engine.get_hand_bbox',side_effect=ValueError('invalid hand')):
            result=self.analyzer.process(self.frame,0)
        self.assertEqual(result.detail,'invalid_hand_landmarks')
        self.assertIsNotNone(result.holistic.face_landmarks)
        self.assertIsNone(result.playing)


class NativePosePipelineTests(unittest.TestCase):
    def test_rejected_identity_anchor_cannot_expose_native_pose(self):
        fixture=pipeline_fixtures.PipelineIntegrationTests()
        fixture.setUp();self.addCleanup(fixture.tearDown)
        fixture.lock()
        fixture.pipeline.last_anchor=np.array([-10000.,-10000.])
        rejected=fixture.step()
        self.assertEqual(rejected.state,'uncertain')
        self.assertIsNone(rejected.pose)
        self.assertIsNone(rejected.pose_landmarks)
        self.assertIsNone(rejected.pose_crop_rect)

    def test_native_pose_only_exposed_for_current_accepted_observation(self):
        fixture=pipeline_fixtures.PipelineIntegrationTests()
        fixture.setUp();self.addCleanup(fixture.tearDown)
        first=fixture.lock()
        self.assertEqual(len(first.pose_landmarks),33)
        target=next(t for t in first.tracks if t.track_id==first.target_id)
        _,rect=crop_person(fixture.frame,target.bbox,fixture.pipeline.config.crop_padding)
        self.assertEqual(first.pose_crop_rect,rect)
        fixture.factory.video_no_pose=True
        missing=fixture.step()
        self.assertIsNone(missing.pose_landmarks)
        self.assertIsNone(missing.pose_crop_rect)


if __name__=='__main__':unittest.main()
