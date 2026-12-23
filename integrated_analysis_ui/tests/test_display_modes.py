from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as Record
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis_worker import CORE, Backend, SessionWorker, configured_emotion_model, configured_toy_model
from status_model import BODY_FIELDS
sys.path.insert(0, str(CORE))
from emotion_inference import EmotionResult, ExponentialEmotionAverage


def scene():
    target = Record(track_id=2, observed=True, bbox=(32, 32, 380, 282))
    predicted = Record(track_id=9, observed=False, bbox=(425, 90, 465, 190))
    points = np.zeros((33, 2))
    visibility = np.zeros(33)
    presence = np.zeros(33)
    points[[11, 13, 15]] = [(100, 160), (130, 190), (150, 210)]
    visibility[[11, 13, 15]] = 1
    presence[[11, 13]] = 1
    pose = Record(points=points, visibility=visibility, presence=presence)
    tracking = Record(target_id=2, tracks=[target, predicted], state='locked', pose=pose,
                      selection_generation=3, posture_partial_pose=False,
                      posture_identity_trusted=True, posture_points=None)
    hand = Record(landmark=[Record(x=.4 + .01 * index, y=.75, z=0) for index in range(21)])
    landmarks = Record(left_hand_landmarks=hand, right_hand_landmarks=None, face_landmarks=None)
    attention = Record(tracking=tracking, target_bbox=target.bbox, playing=True,
                       toy_boxes=[(270, 200, 300, 230)], hand_boxes=[(190, 155, 270, 175)],
                       crop_rect=(40, 45, 380, 160), holistic=landmarks, detail='hand_toy_overlap')
    behavior = Record(statuses=dict.fromkeys(BODY_FIELDS, 'normal'),
                      seat=Record(seat_roi=(35, 55, 345, 245)))
    emotion = Record(label=1, face_bbox=(90, 65, 155, 120))
    return attention, behavior, emotion


class MemoryBackend(Backend):
    def __init__(self, path, status, count=55):
        self.fps = 10
        self.total_frames = count
        self.duration = count / self.fps
        self.index, self.last_time, self.last = 0, None, None
        self.mode = 'preview'
        self.args = Record(landmark_confidence=.7)
        self.core = Record(cv2=cv2)
        self.frame = np.zeros((320, 480, 3), dtype=np.uint8)
        self.attention, self.behavior, self.expression = scene()
        self.reader = Record(read=self.read)
        self.analyzer = Mock()
        self.analyzer.process.return_value = self.attention
        self.analyzer._history = []
        self.analyzer.iou_threshold = 0.0
        self.analyzer.history_ms = 500.0
        self.engine = Mock()
        self.engine.update.return_value = self.behavior
        self.emotion = Mock()
        self.emotion.process.return_value = self.expression
        self.emotion_average = None

    def read(self):
        return ((True, self.frame, self.index * 100) if self.index < self.total_frames
                else (False, None, None))

    def close(self):
        pass


class NoCopyFrame(np.ndarray):
    def copy(self, *args, **kwargs):
        raise AssertionError('Background processing must not copy the preview image')


class DisplayModesTests(unittest.TestCase):
    def test_local_emotion_weights_override_resolves_from_config_directory(self):
        with tempfile.TemporaryDirectory() as temporary:
            settings = Path(temporary) / 'emotion_model.local.json'
            default = Path('default.pth')
            self.assertEqual(configured_emotion_model(settings=settings),
                             (CORE / 'models' / 'dan_semi_round2_seed43.pth', True))
            self.assertEqual(configured_emotion_model(default, settings), (default, True))
            settings.write_text('{"weights": "DAN experiment/round2.pth"}', encoding='utf-8')
            self.assertEqual(configured_emotion_model(default, settings),
                             ((settings.parent / 'DAN experiment' / 'round2.pth').resolve(), False))
            settings.write_text('{"weights":"round2.pth","exponential_average":true}', encoding='utf-8')
            self.assertEqual(configured_emotion_model(default, settings),
                             ((settings.parent / 'round2.pth').resolve(), True))
            settings.write_text('{"weights": ""}', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'weights'):
                configured_emotion_model(default, settings)

    def test_local_toy_model_config_resolves_weights_and_confidence_together(self):
        with tempfile.TemporaryDirectory() as temporary:
            settings = Path(temporary) / 'toy_model.local.json'
            default = Path('default.pt')
            self.assertEqual(configured_toy_model(settings=settings),
                             (CORE / 'models' / 'toy_semisupervised_round3.pt', 0.44))
            self.assertEqual(configured_toy_model(default, settings), (default, 0.44))
            settings.write_text('{"weights": "round3/weights/best.pt", "confidence": 0.44}', encoding='utf-8')
            self.assertEqual(configured_toy_model(default, settings),
                             ((settings.parent / 'round3/weights/best.pt').resolve(), 0.44))
            settings.write_text('{"weights": "best.pt", "confidence": true}', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'confidence'):
                configured_toy_model(default, settings)

    def test_background_observation_uses_exponential_emotion_label(self):
        backend = MemoryBackend(None, None)
        backend.mode = 'background'
        backend.emotion_average = ExponentialEmotionAverage()
        backend.emotion.process.side_effect = [EmotionResult(1, 0.95)] * 4 + [EmotionResult(0, 0.4)]
        packets = [backend.step() for _ in range(5)]
        self.assertEqual(packets[-1]['observation'][4], 1)

    def run_worker(self, directory, mode, limit=None):
        backend = MemoryBackend(None, None)
        if mode == 'background':
            backend.frame = backend.frame.view(NoCopyFrame)
        worker = SessionWorker('sample.mov', save=mode != 'background', output=directory,
                               backend_factory=lambda *args: backend, mode=mode, max_frames=limit)
        worker.run()
        events = dict(worker.events.queue)
        done = events['done']
        self.assertIsNone(done['error'])
        self.assertEqual(backend.analyzer.process.call_count, done['frames'])
        self.assertEqual(backend.engine.update.call_count, done['frames'])
        self.assertEqual(backend.emotion.process.call_count, done['frames'])
        self.assertFalse(backend.frame.any(), 'overlay modified the analysis input')
        return done, worker.preview.get_nowait()

    def test_identical_csv_in_all_modes_even_without_background_save_checkbox(self):
        with tempfile.TemporaryDirectory() as temporary:
            csv_files = []
            for mode in ('preview', 'overlay', 'background'):
                with self.subTest(mode=mode):
                    destination = Path(temporary) / mode
                    done, packet = self.run_worker(destination, mode)
                    self.assertEqual(done['frames'], 55)
                    self.assertTrue(done['completed'])
                    self.assertEqual(done['progress']['processed_frames'], 55)
                    self.assertEqual(list(destination.iterdir()), [Path(done['output'])])
                    csv_files.append(Path(done['output']).read_bytes())
                    if mode == 'background':
                        self.assertIsNone(packet.get('image'))
                        self.assertNotIn('observation', packet)
                        self.assertNotIn('indicators', packet)
                    else:
                        self.assertIsNotNone(packet['image'])
            self.assertEqual(csv_files[0], csv_files[1])
            self.assertEqual(csv_files[0], csv_files[2])

    def test_background_skips_image_manipulation_but_reports_actual_progress(self):
        with tempfile.TemporaryDirectory() as temporary, \
                patch.object(cv2, 'resize', side_effect=AssertionError('unexpected preview resize')), \
                patch.object(cv2, 'cvtColor', side_effect=AssertionError('unexpected preview conversion')), \
                patch.object(cv2, 'rectangle', side_effect=AssertionError('unexpected bounding box')):
            done, packet = self.run_worker(temporary, 'background', limit=7)
        self.assertFalse(done['completed'])
        self.assertEqual(done['frames'], 7)
        self.assertEqual(done['progress']['processed_frames'], 7)
        self.assertEqual(done['progress']['total_frames'], 55)

    def test_visual_overlay_aligns_body_hand_boxes_and_skips_unobserved_points(self):
        backend = MemoryBackend(None, None)
        backend.mode = 'overlay'
        pixels = np.asarray(backend.step()['image'])

        def has_ink(x_coord, y_coord):
            return bool(pixels[y_coord-2:y_coord+3, x_coord-2:x_coord+3].any())

        for point in ((115, 175), (227, 165), (300, 218), (155, 101), (345, 220)):
            with self.subTest(point=point):
                self.assertTrue(has_ink(*point))
        for point in ((150, 210), (425, 140)):
            with self.subTest(point=point):
                self.assertFalse(has_ink(*point))
        self.assertFalse(backend.frame.any())

    def test_portrait_preview_scales_landmarks_and_boxes_together(self):
        backend = MemoryBackend(None, None)
        backend.mode = 'overlay'
        backend.frame = np.zeros((1440, 960, 3), dtype=np.uint8)
        pixels = np.asarray(backend.step()['image'])
        self.assertEqual(pixels.shape[:2], (720, 480))
        self.assertTrue(pixels[85:91, 55:61].any())
        self.assertTrue(pixels[107:112, 148:153].any())
        self.assertFalse(pixels[216:221, 298:303].any())

    def test_recent_toy_only_when_it_accounts_for_current_hand_contact(self):
        from inspection_overlay import recent_contact_boxes
        backend = MemoryBackend(None, None)
        hand_box = (200, 160, 230, 178)
        older_box = (192, 164, 220, 180)
        backend.analyzer._history = [(600, [older_box]), (800, [hand_box])]
        self.assertEqual(recent_contact_boxes(backend.analyzer, backend.attention, 1000), [hand_box])
        self.assertEqual(recent_contact_boxes(backend.analyzer, backend.attention, 1300), [])
        backend.attention.toy_boxes = [hand_box]
        self.assertEqual(recent_contact_boxes(backend.analyzer, backend.attention, 1000), [])

    def test_partial_pose_shows_current_head_and_forearm_only(self):
        backend = MemoryBackend(None, None)
        backend.mode = 'overlay'
        tracking = backend.attention.tracking
        tracking.pose, tracking.state, tracking.posture_partial_pose = None, 'partial_pose', True
        tracking.posture_points = np.array([(110, 110), (120, 140), (140, 160)])
        backend.attention.holistic, backend.attention.crop_rect = None, None
        backend.attention.hand_boxes, backend.attention.toy_boxes = [], []
        backend.expression.face_bbox = None
        pixels = np.asarray(backend.step()['image'])
        self.assertTrue(pixels[108:113, 108:113].any())
        self.assertTrue(pixels[148:153, 128:133].any())
        self.assertFalse(pixels[173:178, 113:118].any())


class TkModeTests(unittest.TestCase):
    def setUp(self):
        import tkinter as tk
        from ui_app import AnalysisApp
        try:
            self.root = tk.Tk()
        except tk.TclError as error:
            self.skipTest(f'No native Tk display: {error}')
        self.addCleanup(self.destroy_window)
        self.root.attributes('-alpha', 0.0)
        self.app = AnalysisApp(self.root, input_path=Path(__file__))
        self.root.update_idletasks()

    def destroy_window(self):
        for timer in self.root.tk.call('after', 'info'):
            self.root.after_cancel(timer)
        self.root.destroy()

    def choose_mode(self, mode):
        from ui_app import MODES
        self.app.mode_menu.current(tuple(MODES).index(mode))
        self.app.mode_menu.event_generate('<<ComboboxSelected>>')
        self.root.update_idletasks()
        self.assertEqual(self.app.mode, mode)

    def test_mode_switch_hides_video_and_retains_progress(self):
        self.choose_mode('background')
        self.assertFalse(self.app.canvas.winfo_ismapped())
        self.assertTrue(self.app.background_panel.winfo_ismapped())
        self.assertFalse(self.app.cards[0].winfo_ismapped())
        self.assertTrue(self.app.progress.winfo_ismapped())
        self.assertGreater(self.app.progress.winfo_rooty(), self.app.message.winfo_rooty())
        self.choose_mode('overlay')
        self.assertTrue(self.app.canvas.winfo_ismapped())
        self.assertTrue(self.app.cards[0].winfo_ismapped())
        backend = MemoryBackend(None, None)
        backend.mode = 'overlay'
        self.app.show_packet(backend.step())
        self.assertTrue(any(self.app.canvas.type(item) == 'image' for item in self.app.canvas.find_all()))
        self.assertIsNotNone(self.app.photo)

    def test_native_progress_background_stop_unknown_duration_and_eof(self):
        self.choose_mode('background')
        backend = MemoryBackend(None, None)
        backend.mode = 'background'
        with patch.object(SessionWorker, 'start'), \
                patch('PIL.ImageTk.PhotoImage', side_effect=AssertionError('background created an image')):
            self.app.start_button.invoke()
            self.assertTrue(self.app.mode_menu.instate(['disabled']))
            session = self.app.worker
            self.assertTrue(session.archive and session.save)
            packet = backend.step()
            packet.pop('observation')
            session.preview.put(packet)
            self.app.poll()
            self.assertIsNone(self.app.packet)
            self.assertIsNone(self.app.photo)
            self.assertEqual(self.app.progress_text['text'], '1%')
            self.app.stop_button.invoke()
            self.assertTrue(session.stop_requested.is_set())
            session.events.put(('done', dict(output=None, frames=1, error=None,
                               progress=packet, completed=False, stopped=True)))
            self.app.poll()
            self.assertIn('已停止', self.app.badge['text'])
            self.assertEqual(self.app.progress['value'], 1)
            self.assertIsNone(self.app.last_output)
            self.app.start_button.invoke()
            session = self.app.worker
            packet = dict(packet, processed_frames=17, total_frames=0, duration=0)
            session.preview.put(packet)
            self.app.poll()
            self.assertEqual(str(self.app.progress['mode']), 'indeterminate')
            self.assertIn('17', self.app.progress_text['text'])
            session.events.put(('done', dict(output='again.csv', frames=17, error=None,
                               progress=packet, completed=True, stopped=False)))
            self.app.poll()
            self.assertEqual(str(self.app.progress['mode']), 'determinate')
            self.assertEqual(self.app.progress_text['text'], '100%')
            self.assertTrue(self.app.finished)
