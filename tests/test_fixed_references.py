"""One-subject, stationary-camera calibration persistence and recovery."""
from dataclasses import replace
import unittest

from behavior_engine import BehaviorEngine
from motion_detection import MotionDetector
from tracking_pipeline import PipelineConfig
from tests.test_motion import pose
from tests.test_posture import detector, calibrate, pose as posture_pose
import tests.test_pipeline as pipeline_fixtures
from tests.test_dual_loss_pipeline import analysis, FRAME_SHAPE


class FixedMotionReferences(unittest.TestCase):
    def calibrated(self):
        item = MotionDetector()
        for ms in range(0, 501, 50):
            item.update(pose(), ms, scale=100)
        return item

    def test_shortened_ear_distance_does_not_inflate_head_turn(self):
        item = self.calibrated()
        current = pose(nose=.1)
        current.points[7], current.points[8] = [485, 300], [515, 300]
        result = item.update(current, 600)
        self.assertAlmostEqual(result.metrics['head_turn_from_neutral'], .1)
        self.assertEqual(result.metrics['reference_face_width_px'], 60)
        self.assertEqual(result.turn_count, 0)

    def test_eye_fallback_has_its_own_frozen_distance(self):
        item = MotionDetector()
        for ms in range(0, 501, 50):
            current = pose()
            current.visibility[[7, 8]] = .1
            result = item.update(current, ms)
        self.assertEqual(result.metrics['face_pair'], 'eyes')
        current.points[2], current.points[5] = [490, 285], [510, 285]
        result = item.update(current, 600)
        self.assertEqual(result.metrics['reference_face_width_px'], 30)

    def test_reselection_reset_retains_scales_neutral_but_clears_turns(self):
        item = self.calibrated()
        item.update(pose(nose=.2), 600)
        item.reset(preserve_reference=True)
        result = item.update(pose(nose=-.2, scale=150), 700, scale=180)
        self.assertEqual(item.scale, 100)
        self.assertEqual(result.metrics['reference_face_width_px'], 60)
        self.assertEqual(result.head_state, 'normal')
        self.assertEqual(result.turn_count, 1)

    def test_new_video_starts_with_new_measurements(self):
        item = self.calibrated()
        item.reset()
        result = item.update(pose(scale=200), 0)
        self.assertEqual(item.scale, 200)
        self.assertEqual(result.metrics['reference_face_width_px'], 120)
        self.assertEqual(result.head_state, 'calibrating')

    def test_engine_controls_and_generation_preserve_first_scale(self):
        item = BehaviorEngine()
        first = analysis(0, has_pose=True)
        item.update(first, FRAME_SHAPE)
        self.assertEqual(item.motion.scale, 50)
        item.reset()
        second = analysis(100, has_pose=True, generation=2)
        second.statistics[7]['median_width'] = 120
        item.update(second, FRAME_SHAPE)
        self.assertEqual(item.motion.scale, 50)
        second.selection_generation = 3
        second.timestamp_ms = 200
        item.update(second, FRAME_SHAPE)
        self.assertEqual(item.motion.scale, 50)


class FixedPostureReference(unittest.TestCase):
    def test_reset_keeps_width_and_head_height_but_restarts_hold(self):
        item = detector()
        calibrate(item)
        item.update(posture_pose(head_y=90, arm_y=90), 300)
        item.reset_observations()
        result = item.update(posture_pose(head_y=90, arm_y=90, shoulder_width=200), 400)
        self.assertEqual(result.baseline_shoulder_width, 100)
        self.assertEqual(result.baseline_head_y, 50)
        self.assertEqual(result.held_seconds, 0)
        self.assertEqual(result.state, 'candidate')
        item.reset()
        self.assertFalse(item.baseline_ready)


class DefaultPoseRecovery(unittest.TestCase):
    def test_no_timed_rebuild_and_same_instance_can_recover(self):
        fixture = pipeline_fixtures.PipelineIntegrationTests()
        fixture.setUp()
        self.addCleanup(fixture.tearDown)
        self.assertEqual(PipelineConfig().pose_recovery_seconds, 0)
        fixture.pipeline.config = replace(fixture.pipeline.config, pose_recovery_seconds=0)
        first = fixture.lock()
        original = fixture.factory.video_instances()[-1]
        fixture.factory.video_no_pose = True
        for _ in range(60):
            result = fixture.step()
        self.assertEqual(result.target_id, first.target_id)
        self.assertEqual(result.pose_recovery_count, 0)
        self.assertFalse(original.closed)
        fixture.factory.video_no_pose = False
        result = fixture.step()
        self.assertEqual(result.state, 'locked')
        self.assertIs(fixture.factory.video_instances()[-1], original)


if __name__ == '__main__':
    unittest.main()
