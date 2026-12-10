import csv
from pathlib import Path
from queue import Empty
import sys
import tempfile
from threading import Event
import time
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis_worker import Backend, CompactExport, SessionWorker
from overall import Thresholds, WindowTotals
from status_model import BODY_FIELDS, CSV_FIELDS, canvas_roi, indicators


def normal():
    return dict.fromkeys(BODY_FIELDS, 'normal')


class PresentationTests(unittest.TestCase):
    def test_three_expression_classes(self):
        for value, expected in ((0, '中性'), (1, '正向'), (2, '未偵測')):
            self.assertEqual(indicators(value, None, normal())[0].text, expected)

    def test_each_confirmed_negative_overrides_unknown_other_parts(self):
        for field in BODY_FIELDS:
            states = dict.fromkeys(BODY_FIELDS, 'unknown')
            states[field] = 'active'
            self.assertEqual(indicators(2, None, states)[1].text, '有')

    def test_single_hand_does_not_count_as_negative(self):
        states = dict(normal(), left_wave='active', right_wave='normal')
        self.assertEqual(indicators(0, False, states)[1].text, '未觸發')

    def test_missing_candidate_and_calibrating_are_not_no_action(self):
        for state, expected in (('unknown', '無法判斷'), ('candidate', '確認中'), ('calibrating', '校正中')):
            self.assertEqual(indicators(2, None, dict(normal(), table_rest=state))[1].text, expected)

    def test_task_unknown_is_not_no_contact(self):
        self.assertEqual([indicators(0, value, normal())[2].text for value in (True, False, None)],
                         ['進行中', '未接觸', '無法判斷'])

    def test_roi_maps_preview_letterbox_to_processing_coordinates(self):
        # 1280x720 image fitted into 800x600 -> 800x450, top=75.
        roi = canvas_roi((80, 120), (400, 345), (1280, 720), (800, 600), (1920, 1080))
        self.assertEqual(roi, (192, 108, 960, 648))
        self.assertEqual(canvas_roi((400, 345), (80, 120), (1280, 720), (800, 600), (1920, 1080)), roi)

    def test_roi_rejects_black_bars_and_tiny_rectangles(self):
        self.assertIsNone(canvas_roi((10, 20), (700, 500), (1280, 720), (800, 600), (1920, 1080)))
        self.assertIsNone(canvas_roi((10, 100), (12, 102), (1280, 720), (800, 600), (1920, 1080)))


class ExportTests(unittest.TestCase):
    def make_export(self, directory):
        return CompactExport(Path(directory), Path('sample.mov'))

    def read(self, export):
        with export.path.open(encoding='utf-8-sig', newline='') as stream:
            return list(csv.DictReader(stream))

    def test_exact_core_five_second_gates(self):
        with tempfile.TemporaryDirectory() as directory:
            export = self.make_export(directory)
            # 10fps: 3 contact frames in 3 different seconds, 5 positive frames,
            # and exactly 5 confirmed table-rest frames. A candidate is not active.
            for i in range(50):
                states = dict(normal(), table_rest='active' if i < 5 else 'candidate')
                playing = i // 10 < 3 and i % 10 < 3
                export.add((i * 100, 1, 1, playing, 1 if i < 5 else 0, states, i))
            export.close(5.0)
            rows = self.read(export)
            self.assertEqual(len(rows), 1)
            self.assertEqual(tuple(rows[0]), CSV_FIELDS)
            self.assertEqual([rows[0][k] for k in ('emotion', 'negative_action', 'toy_interaction')], ['1', '1', '1'])
            self.assertEqual(rows[0]['partial_window'], '0')
            self.assertEqual(len(list(Path(directory).iterdir())), 1)
            self.assertEqual(export.logger.rows, [])
            self.assertEqual(export.totals.judgments(Thresholds()), ('高動機', '壓力高'))

    def test_four_frames_dont_count_and_emotion_tie_is_missing(self):
        with tempfile.TemporaryDirectory() as directory:
            export = self.make_export(directory)
            for i in range(10):
                export.add((i * 100, 1, 1, False, 1 if i < 5 else 2,
                            dict(normal(), head_shake='active' if i < 4 else 'normal'), i))
            export.close(1.0)
            row = self.read(export)[0]
            self.assertEqual(row['negative_action'], '0')
            self.assertEqual(row['emotion'], '2')
            self.assertEqual(row['partial_window'], '1')

    def test_missing_data_remains_unknown(self):
        with tempfile.TemporaryDirectory() as directory:
            export = self.make_export(directory)
            export.add((0, None, 0, None, 2, {}, 0))
            export.close(0.1)
            row = self.read(export)[0]
            self.assertEqual([row[k] for k in ('emotion', 'negative_action', 'toy_interaction')], ['2'] * 3)

    def test_identity_generation_split_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            export = self.make_export(directory)
            for i, (target, generation) in enumerate(((1, 1), (2, 2), (1, 3))):
                export.add((i * 100, target, generation, False, 0, normal(), i))
            export.close(0.3)
            rows = self.read(export)
            self.assertEqual([(r['target_id'], r['selection_generation']) for r in rows], [('1', '1'), ('2', '2'), ('1', '3')])
            self.assertTrue(all(r['partial_window'] == '1' for r in rows))
            self.assertEqual(export.totals.windows, 1)


class OverallTests(unittest.TestCase):
    def test_exact_cutoffs_with_unknown_and_multiple_ids(self):
        totals = WindowTotals()
        for index in range(10):
            row = dict(toy_interaction=1 if index < 6 else 2,
                       negative_action=1 if index == 0 else 0)
            totals.add_window([row, row] if index == 0 else [row])
        self.assertEqual((totals.windows, totals.toy_windows, totals.negative_windows), (10, 6, 1))
        self.assertEqual(totals.judgments(Thresholds()), ('高動機', '壓力高'))
        self.assertEqual(totals.judgments(Thresholds.from_values('60.01', '10.01')), ('未達門檻', '未達門檻'))

    def test_unknown_metrics_do_not_trigger_at_zero_threshold(self):
        totals = WindowTotals()
        totals.add_window([dict(toy_interaction=2, negative_action=2)])
        self.assertEqual(totals.judgments(Thresholds.from_values('0', '0')), ('無法判斷', '無法判斷'))

    def test_thresholds_validation_and_reload(self):
        for value in ('', 'nan', '-1', '100.01', '5.123', 'inf'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                Thresholds.from_values(value, 10)
        with tempfile.TemporaryDirectory() as directory:
            settings = Path(directory) / 'admin_settings.json'
            self.assertEqual(Thresholds.load(settings), Thresholds())
            thresholds = Thresholds.from_values('62.5', 12)
            thresholds.save(settings)
            self.assertEqual(Thresholds.load(settings), thresholds)


class FakeBackend:
    def __init__(self, path, status):
        self.index, self.closed, self.commands = 0, False, []
        self.fps = 10
        status('ready')

    def step(self):
        if self.index == 20:
            return None
        i = self.index
        self.index += 1
        return dict(timestamp=i / 10, observation=(i * 100, 1, 1, False, 0, normal(), i))

    def command(self, name, value):
        self.commands.append((name, value))
        return 'command done', True

    def close(self):
        self.closed = True


class WorkerTests(unittest.TestCase):
    def backend_factory(self, *args):
        self.instance = FakeBackend(*args)
        return self.instance

    def wait_event(self, worker, name):
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            event, value = worker.events.get(timeout=2)
            if event == name:
                return value
        self.fail(f'No {name} event')

    def test_no_export_by_default_and_all_frames_analyzed(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'no_results'
            worker = SessionWorker('fake.mov', output=output, backend_factory=self.backend_factory)
            worker.start()
            worker.join(3)
            self.assertFalse(worker.is_alive())
            done = self.wait_event(worker, 'done')
            self.assertEqual(done['frames'], 20)
            self.assertIsNone(done['error'])
            self.assertFalse(output.exists())
            self.assertIsNone(done['output'])
            self.assertEqual(done['totals'].windows, 1)
            self.assertTrue(self.instance.closed)
            self.assertEqual(worker.preview.qsize(), 1)
            self.assertEqual(worker.preview.get_nowait()['timestamp'], 1.9)

    def test_pause_processes_commands_and_stop_releases_resources(self):
        worker = SessionWorker('fake.mov', backend_factory=self.backend_factory)
        worker.paused.set()
        worker.start()
        self.wait_event(worker, 'paused')
        self.assertEqual(self.instance.index, 0)
        worker.commands.put(('select', 7))
        self.wait_event(worker, 'invalidate')
        self.assertEqual(self.instance.commands, [('select', 7)])
        worker.stop_requested.set()
        worker.join(3)
        self.assertFalse(worker.is_alive())
        self.assertTrue(self.instance.closed)
        self.assertTrue(self.wait_event(worker, 'done')['stopped'])

    def test_worker_exports_final_partial_window_next_to_source_video(self):
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / 'fake.mov'
            worker = SessionWorker(video, save=True,
                backend_factory=self.backend_factory, max_frames=7)
            worker.start()
            worker.join(3)
            done = self.wait_event(worker, 'done')
            self.assertEqual(done['frames'], 7)
            self.assertIsNone(done['error'])
            self.assertEqual(Path(done['output']).parent, video.parent)
            with open(done['output'], encoding='utf-8-sig', newline='') as stream:
                row = next(csv.DictReader(stream))
            self.assertEqual(row['partial_window'], '1')

    def test_failure_still_closes_backend(self):
        def factory(*args):
            backend = self.backend_factory(*args)
            def fail():
                raise RuntimeError('intentional test error')
            backend.step = fail
            return backend
        worker = SessionWorker('fake.mov', backend_factory=factory)
        worker.start()
        worker.join(3)
        self.assertIn('intentional test error', self.wait_event(worker, 'done')['error'])
        self.assertTrue(self.instance.closed)


if __name__ == '__main__':
    unittest.main()
