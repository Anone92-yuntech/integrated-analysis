"""Calibrated single head points, independent pose admission and CSV confirmation."""
from copy import deepcopy
from dataclasses import replace
import io
import unittest
from unittest.mock import Mock

import numpy as np

from posture_detection import PostureConfig, TableRestDetector
from tracking_pipeline import FrameAnalysis, TrackingPipeline
from target_selection import TrackObservation
from behavior_engine import BehaviorEngine
from window_log import WindowLog
import tests.test_pipeline as fixtures
from tests.test_posture import pose


def calibrated(only_nose=False, head_height_only=False):
    detector=TableRestDetector(PostureConfig(baseline_seconds=.2, baseline_min_samples=3,
        head_height_only=head_height_only, hold_seconds=2 if head_height_only else 1))
    reference=pose()
    reference.points[7]=[70,80]
    reference.points[2]=[90,40]
    if only_nose:reference.visibility[1:11]=0
    for ms in (0,100,200):detector.update(reference,ms,bbox=(0,0,200,300))
    assert detector.baseline_ready
    return detector,reference


def partial(reference,index=7,drop=40):
    result=deepcopy(reference)
    result.points[:11,1]+=drop
    result.points[13],result.points[15]=[50,50+drop],[150,50+drop]
    result.visibility[:13]=0
    result.visibility[index]=1
    result.visibility[[14,16]]=0
    return result


class PartialHeadTests(unittest.TestCase):
    def test_head_height_only_confirms_exactly_at_two_seconds_without_arms(self):
        detector, reference = calibrated(head_height_only=True)
        current = partial(reference, 7, drop=.1)
        current.visibility[11:] = 0
        for timestamp in [*range(300, 2300, 100), 2299]:
            self.assertEqual(detector.update(current, timestamp).state, 'candidate')
        result = detector.update(current, 2300)
        self.assertEqual(result.detail, 'head_below_baseline_confirmed')
        self.assertEqual(result.held_seconds, 2)
        self.assertIsNone(result.forearm_distance_ratio)
        self.assertEqual(detector.update(partial(reference, 7, drop=0), 2400).state, 'normal')
        self.assertEqual(detector.update(current, 2500).held_seconds, 0)
        self.assertEqual(detector.update(None, 2600).state, 'unknown')
        self.assertEqual(detector.update(current, 2700).held_seconds, 0)

    def test_each_of_eleven_calibrated_head_points_can_confirm_without_shoulders(self):
        for index in range(11):
            with self.subTest(index=index):
                detector,reference=calibrated()
                current=partial(reference,index)
                for ms in range(300,1301,100):
                    result=detector.update(current,ms,bbox=(0,0,200,300))
                self.assertEqual(result.state,'resting')
                self.assertEqual(result.head_landmark_index,index)
                self.assertAlmostEqual(result.head_drop_ratio,.4)
                self.assertAlmostEqual(result.forearm_distance_ratio,0)
                self.assertEqual(result.baseline_shoulder_width,100)

    def test_feature_offset_does_not_manufacture_head_drop(self):
        detector,reference=calibrated()
        current=partial(reference,7,drop=0)
        for ms in range(300,1401,100):result=detector.update(current,ms)
        self.assertEqual(result.state,'normal')
        self.assertEqual(result.head_drop_ratio,0)

    def test_switch_between_calibrated_features_preserves_real_continuous_hold(self):
        detector,reference=calibrated()
        for ms in range(300,1301,100):
            result=detector.update(partial(reference,7 if ms<800 else 2),ms)
        self.assertEqual(result.state,'resting')
        self.assertEqual(result.held_seconds,1)
        self.assertEqual(result.head_landmark_index,2)

    def test_unmeasured_feature_is_unknown_and_does_not_learn_a_resting_baseline(self):
        detector,reference=calibrated(only_nose=True)
        before=detector.calibration_reference
        result=detector.update(partial(reference,7),300)
        self.assertEqual(result.state,'unknown')
        self.assertEqual(result.detail,'head_reference_unavailable')
        self.assertEqual(detector.calibration_reference,before)

    def test_missing_elbow_or_wrist_and_low_head_quality_break_hold(self):
        for kind in ('elbow','wrist','head'):
            with self.subTest(kind=kind):
                detector,reference=calibrated()
                current=partial(reference)
                detector.update(current,300)
                broken=deepcopy(current)
                broken.presence[{'elbow':13,'wrist':15,'head':7}[kind]]=.69
                result=detector.update(broken,400)
                self.assertEqual(result.state,'unknown')
                self.assertEqual(detector.update(current,500).held_seconds,0)

    def test_reference_offsets_and_scale_are_frozen_across_later_observations(self):
        detector,reference=calibrated()
        before=detector.calibration_reference
        for ms in range(300,1501,100):detector.update(partial(reference,7),ms)
        detector.reset_observations()
        detector.update(partial(reference,2),1600)
        self.assertEqual(detector.calibration_reference,before)

    def test_signature_uses_current_raw_head_and_reliable_forearm_only(self):
        detector,reference=calibrated()
        current=partial(reference,7)
        signature,reason=detector.evidence_signature(current,(0,0,200,300))
        self.assertEqual(reason,'')
        np.testing.assert_array_equal(signature[0],current.points[7])
        np.testing.assert_array_equal(signature[1:],current.points[[13,15]])
        current.points[15,0]=400
        self.assertEqual(detector.evidence_signature(current,(0,0,200,300))[1],'forearm_unavailable')


class PartialPipelineTests(unittest.TestCase):
    def fixture(self, baseline=True, head_height_only=False):
        item=fixtures.PipelineIntegrationTests()
        item.setUp();self.addCleanup(item.tearDown)
        if head_height_only:
            pipeline = item.pipeline
            pipeline.config = replace(pipeline.config, posture_head_height_only=True, posture_hold_seconds=2)
            pipeline.posture_detector = TableRestDetector(pipeline.config.posture_config())
        first=item.calibrate_posture() if baseline else item.lock()
        return item,first

    def test_height_only_uses_one_head_point_after_shoulder_and_arm_loss(self):
        item, first = self.fixture(head_height_only=True)
        self.lower(item)
        instance = item.factory.video_instances()[-1]
        original = instance.detect_for_video

        def detect(*args):
            result = original(*args)
            for index, point in enumerate(result.pose_landmarks[0]):
                if index != 7:
                    point.visibility = .1
            return result

        instance.detect_for_video = detect
        for _ in range(21):
            result = item.step()
        self.assertEqual(result.detail, 'partial_posture_head')
        self.assertEqual(result.posture_points.shape, (1, 2))
        self.assertEqual(result.selection_generation, first.selection_generation)
        self.assertIsNone(result.pose)
        self.assertEqual(BehaviorEngine().update(result, item.frame.shape).statuses['table_rest'], 'active')

    def lower(self,item):
        item.factory.invalid_video_shoulders=True
        item.factory.video_head_y=.65
        item.factory.video_forearm_y=.67

    def test_low_shoulders_can_confirm_table_rest_but_do_not_feed_other_modules(self):
        item,first=self.fixture()
        self.lower(item)
        result=item.step()
        self.assertEqual(result.state,'partial_pose')
        self.assertTrue(result.posture_identity_trusted)
        self.assertTrue(result.posture_partial_pose)
        self.assertIsNone(result.pose)
        self.assertIsNone(result.pose_landmarks)
        self.assertEqual(result.posture_points.shape,(3,2))
        self.assertEqual(result.posture.state,'candidate')
        for _ in range(10):result=item.step()
        behavior=BehaviorEngine().update(result,item.frame.shape)
        self.assertEqual(behavior.statuses['table_rest'],'active')
        self.assertEqual(behavior.statuses['head_shake'],'unknown')
        self.assertEqual(behavior.statuses['both_wave'],'unknown')
        self.assertEqual(result.selection_generation,first.selection_generation)

    def test_good_partial_evidence_does_not_trigger_ten_second_pose_reselection(self):
        item,first=self.fixture()
        self.lower(item)
        for _ in range(125):result=item.step()
        self.assertEqual(result.target_id,first.target_id)
        self.assertEqual(result.selection_generation,first.selection_generation)
        self.assertEqual(result.auto_reset_count,0)
        self.assertEqual(result.pose_recovery_count,0)
        self.assertEqual(result.pose_failure_seconds,0)
        self.assertEqual(result.posture.state,'resting')

    def test_one_inside_head_feature_can_survive_other_invalid_head_locations(self):
        item,_=self.fixture()
        self.lower(item)
        item.factory.invalid_video_shoulders=False
        instance=item.factory.video_instances()[-1]
        original=instance.detect_for_video
        def detect(*args):
            result=original(*args)
            for index,point in enumerate(result.pose_landmarks[0][:11]):
                if index!=7:point.x=2.
            return result
        instance.detect_for_video=detect
        result=item.step()
        self.assertTrue(result.posture_partial_pose)
        self.assertEqual(result.posture.head_landmark_index,7)

    def test_manual_observed_id_can_resume_partial_using_fixed_video_baseline(self):
        item,first=self.fixture()
        before=item.pipeline.posture_detector.calibration_reference
        item.pipeline.select_target(first.target_id)
        self.assertIsNone(item.pipeline.last_anchor)
        self.lower(item)
        result=item.step()
        self.assertTrue(result.posture_partial_pose)
        self.assertEqual(result.posture.held_seconds,0)
        self.assertEqual(item.pipeline.posture_detector.calibration_reference,before)

    def test_incomplete_baseline_cannot_use_partial_pose(self):
        item,_=self.fixture(baseline=False)
        self.lower(item)
        result=item.step()
        self.assertFalse(result.posture_partial_pose)
        self.assertEqual(result.posture.state,'unknown')

    def test_complete_model_loss_never_reuses_partial_points(self):
        item,_=self.fixture()
        self.lower(item)
        self.assertTrue(item.step().posture_partial_pose)
        item.factory.video_no_pose=True
        missing=item.step()
        self.assertFalse(missing.posture_identity_trusted)
        self.assertIsNone(missing.posture_points)
        self.assertEqual(missing.posture.state,'unknown')
        item.factory.video_no_pose=False
        self.assertEqual(item.step().posture.held_seconds,0)

    def test_missing_actual_person_box_cannot_use_partial_evidence(self):
        item,_=self.fixture()
        self.lower(item)
        item.detector.detections=np.empty((0,5),dtype=float)
        result=item.step()
        self.assertFalse(result.posture_partial_pose)
        self.assertEqual(result.posture.state,'unknown')
        self.assertEqual(BehaviorEngine().update(result,item.frame.shape).statuses['table_rest'],'unknown')

    def test_identity_ambiguity_quarantines_partial_until_full_pose_recovers(self):
        item,_=self.fixture()
        self.lower(item)
        item.pipeline._partial_posture_ambiguity=Mock(return_value='partial_posture_ambiguous_with_id_2')
        rejected=item.step()
        self.assertEqual(rejected.state,'uncertain')
        self.assertFalse(rejected.posture_identity_trusted)
        item.pipeline._partial_posture_ambiguity.return_value=''
        self.assertFalse(item.step().posture_partial_pose)
        item.factory.invalid_video_shoulders=False
        self.assertEqual(item.step().state,'locked')

    def test_competing_person_must_contain_head_and_both_arm_endpoints(self):
        signature=np.array([[200,160],[150,280],[240,280]],dtype=float)
        source=TrackObservation(1,np.array([100.,100.,300.,400.]),True,10,0,0)
        other=TrackObservation(2,np.array([80.,80.,320.,420.]),True,10,0,0)
        self.assertIn('id_2',TrackingPipeline._partial_posture_ambiguity(signature,source,[source,other]))
        other.observed=False
        self.assertEqual(TrackingPipeline._partial_posture_ambiguity(signature,source,[source,other]),'')
        other.observed=True;other.bbox=np.array([140.,250.,300.,400.])
        self.assertEqual(TrackingPipeline._partial_posture_ambiguity(signature,source,[source,other]),'')

    def test_disabling_partial_branch_restores_full_pose_gate(self):
        item,_=self.fixture()
        item.pipeline.config=replace(item.pipeline.config,partial_table_rest=False)
        self.lower(item)
        result=item.step()
        self.assertFalse(result.posture_partial_pose)
        self.assertEqual(result.posture.state,'unknown')


class PartialWindowTests(unittest.TestCase):
    def test_first_confirmed_frame_counts_only_in_its_own_window(self):
        log = WindowLog(io.StringIO(), table_rest_min_frames=1)
        log.add(4990, 7, 1, False, 0, {'table_rest': 'candidate'})
        log.add(5000, 7, 1, False, 0, {'table_rest': 'active', 'head_shake': 'active'})
        log.finish(5.01)
        self.assertEqual([row['table_rest'] for row in log.rows], [0, 1])
        self.assertEqual(log.rows[1]['head_shake'], 0)

    def test_confirmed_partial_posture_still_needs_five_active_frames(self):
        for end_ms,active,label in ((1600,4,0),(1700,5,1)):
            with self.subTest(end_ms=end_ms):
                detector,reference=calibrated()
                engine=BehaviorEngine()
                log=WindowLog(io.StringIO())
                current=partial(reference,7)
                track=TrackObservation(7,np.array([0.,0.,200.,300.]),True,10,0,0)
                for index,ms in enumerate(range(300,end_ms+1,100)):
                    posture=detector.update(current,ms,bbox=track.bbox)
                    analysis=FrameAnalysis([track],7,None,'partial_pose','partial_posture_landmarks',{},ms,
                        posture=posture,posture_identity_trusted=True,posture_partial_pose=True)
                    result=engine.update(analysis,(480,640,3))
                    log.add(ms,7,1,None,2,result.statuses,source_frame_index=index)
                log.finish(end_seconds=(end_ms+100)/1000)
                self.assertEqual(log.rows[0]['table_rest_active_frames'],active)
                self.assertEqual(log.rows[0]['table_rest_unknown_frames'],10)
                self.assertEqual(log.rows[0]['table_rest'],label)


if __name__=='__main__':unittest.main()
