from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from test_ui_logic import FakeBackend
from analysis_worker import SessionWorker
from batch_queue import BackgroundBatch
from overall import Thresholds
from video_archive import archived_path, folder_videos, move_without_replacement, prepare_video, result_pair, retry_video


class VideoArchiveTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def video(self, name):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b'original video')
        return path

    def finished(self, worker):
        while not worker.events.empty():
            event, value = worker.events.get_nowait()
            if event == 'done':
                return value
        self.fail('no completion event')

    def analyze(self, video, **options):
        worker = SessionWorker(video, backend_factory=options.pop('backend_factory', FakeBackend),
                               archive=True, **options)
        worker.run()
        return self.finished(worker)

    def test_case_insensitive_sorted_first_level_and_named_export(self):
        start = self.video('Zoo.MOV')
        first = self.video('a.Mp4')
        self.video('sub/skip.avi')
        self.assertEqual(folder_videos(self.root), [first, start])
        seen = []

        def open_moved(path, notify):
            seen.append(path)
            self.assertFalse(first.exists())
            self.assertEqual(path.read_bytes(), b'original video')
            self.assertFalse(path.with_suffix('.csv').exists())
            return FakeBackend(path, notify)

        done = self.analyze(first, backend_factory=open_moved)
        moved, = seen
        self.assertEqual(moved, archived_path(first))
        self.assertTrue(done['completed'], done)
        self.assertEqual(result_pair(moved.parent), (moved, moved.with_suffix('.csv')))
        self.assertNotIn(moved, folder_videos(self.root))
        self.assertEqual(folder_videos(self.root), [start])
        self.assertEqual(list(moved.parent.glob('*.tmp')), [])

    def test_same_name_rejected_before_two_jobs_start(self):
        first = self.video('Person.mp4')
        second = self.video('person.MOV')
        batch = BackgroundBatch()
        ids = batch.add_folder(self.root)
        batch.start()
        self.assertEqual([batch.jobs[key].state for key in ids], ['error', 'error'])
        self.assertFalse(batch.active)
        self.assertTrue(first.exists() and second.exists())
        with self.assertRaisesRegex(ValueError, '同名衝突'):
            prepare_video(first)

    def test_reserved_destination_and_failed_move_preserve_originals(self):
        original = self.video('sample.mp4')
        existing = self.video('sample/sample.mp4')
        with self.assertRaisesRegex(FileExistsError, '已被占用'):
            prepare_video(original)
        self.assertEqual(existing.read_bytes(), original.read_bytes())
        other = self.video('other.mov')
        with patch('video_archive.move_without_replacement', side_effect=PermissionError('locked')):
            with self.assertRaisesRegex(PermissionError, 'locked'):
                prepare_video(other)
        self.assertTrue(other.exists())
        self.assertFalse(archived_path(other).parent.exists())

    def test_stop_keeps_moved_file_and_can_retry_directly(self):
        video = self.video('stop.mp4')
        worker = None

        def stop_after_first_frame(path, status):
            backend = FakeBackend(path, status)
            step = backend.step

            def stop():
                worker.stop_requested.set()
                return step()

            backend.step = stop
            return backend

        worker = SessionWorker(video, archive=True, backend_factory=stop_after_first_frame)
        worker.run()
        stopped = self.finished(worker)
        moved = archived_path(video)
        self.assertTrue(stopped['stopped'])
        self.assertEqual(stopped['frames'], 1)
        self.assertIsNone(stopped['output'])
        self.assertEqual(stopped['video_path'], moved)
        self.assertFalse(moved.with_suffix('.csv').exists())
        self.assertFalse(moved.with_suffix('.txt').exists())
        self.assertEqual(retry_video(moved.parent), moved)
        outcome = self.analyze(retry_video(moved.parent))
        self.assertTrue(outcome['completed'], outcome)
        self.assertEqual(result_pair(moved.parent), (moved, moved.with_suffix('.csv')))
        with self.assertRaisesRegex(ValueError, '已有 CSV'):
            retry_video(moved.parent)

    def test_decode_truncation_and_output_failure_do_not_publish(self):
        def truncated(path, status):
            backend = FakeBackend(path, status)
            backend.total_frames = 100
            return backend

        first = self.analyze(self.video('truncated.mov'), backend_factory=truncated)
        self.assertIn('20/100', first['error'])
        self.assertEqual(list(first['video_path'].parent.glob('*.csv')), [])
        with patch('analysis_worker.NamedTemporaryFile', side_effect=PermissionError('read only')):
            second = self.analyze(self.video('unwritable.mov'))
        self.assertIn('read only', second['error'])
        self.assertIsNone(second['output'])
        self.assertTrue(second['video_path'].is_file())

    def test_existing_result_won_race_without_overwriting(self):
        def external_write(source, destination):
            destination.write_bytes(b'external result')
            move_without_replacement(source, destination)

        with patch('analysis_worker.move_without_replacement', side_effect=external_write):
            done = self.analyze(self.video('race.mp4'))
        self.assertIn('無法發布 CSV', done['error'])
        self.assertFalse(done['completed'])
        self.assertIsNone(done['output'])
        self.assertEqual(done['video_path'].with_suffix('.csv').read_bytes(), b'external result')
        self.assertEqual(list(done['video_path'].parent.glob('*.tmp')), [])

    def test_summary_uses_selected_thresholds_and_keeps_existing_text(self):
        thresholds = Thresholds.from_values(0, 0)
        done = self.analyze(self.video('summary.mp4'), thresholds=thresholds)
        csv = Path(done['output'])
        summary = csv.with_suffix('.txt')
        self.assertEqual(Path(done['summary']), summary)
        self.assertEqual(done['judgments'], ('高動機', '壓力高'))
        self.assertEqual(summary.read_text(encoding='utf-8'), '動機：高動機\n壓力：壓力高\n')
        self.assertIsNone(done['summary_warning'])

        existing = self.video('manual/manual.txt')
        done = self.analyze(self.video('manual/manual.mp4'))
        self.assertTrue(done['completed'])
        self.assertTrue(Path(done['output']).exists())
        self.assertIsNone(done['summary'])
        self.assertIn('無法儲存摘要 TXT', done['summary_warning'])
        self.assertEqual(existing.read_bytes(), b'original video')
        self.assertEqual(list(existing.parent.glob('*.tmp')), [])

    def test_strict_pairing_and_legacy_backups(self):
        folder = self.root / 'Sample'
        folder.mkdir()
        with self.assertRaisesRegex(ValueError, '缺少支援的影片'):
            result_pair(folder)
        video = self.video('Sample/sample.MOV')
        with self.assertRaisesRegex(ValueError, '缺少 CSV'):
            result_pair(folder)
        csv = self.video('Sample/other.csv')
        with self.assertRaisesRegex(ValueError, '不同名'):
            result_pair(folder)
        named = csv.rename(folder / 'SAMPLE.CSV')
        self.video('Sample/sample.backup-20261208_010203-ab123abc.csv')
        self.video('Sample/sample.backup-20261208_010203-ab123abc.csv.bak')
        self.video('Sample/sample_notes.txt')
        self.video('Sample/.analysis-abcd.tmp')
        self.assertEqual(result_pair(folder), (video, named))
        extra = self.video('Sample/another.csv')
        with self.assertRaisesRegex(ValueError, '多份 CSV'):
            result_pair(folder)
        extra.unlink()
        second_video = self.video('Sample/another.MP4')
        with self.assertRaisesRegex(ValueError, '多部影片'):
            result_pair(folder)
        second_video.unlink()
        video.rename(folder / 'not-sample.mov')
        with self.assertRaisesRegex(ValueError, '不同名'):
            result_pair(folder)
