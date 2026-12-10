import csv
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from review_data import Bookmark, ReviewDocument, pairing_warnings
from review_video import ReviewVideo
from status_model import CSV_FIELDS


def create_export(directory, filename='demo_20261124_091000_ab123c_results.csv'):
    path = Path(directory) / filename
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        csv.writer(stream).writerows([
            (*CSV_FIELDS, 'comment'),
            (390, 395, 1, 1, 1, 0, 1, 1, '保留,這欄'),
            (390, 395, 2, 2, 2, 2, 0, 1, '同窗另一人'),
            (395, 400, 2, 2, 0, 0, 0, 0, ''),
            (405, 410, 2, 2, 2, 0, 1, 'True', '片尾')])
    return path


def create_video(directory):
    path = Path(directory) / 'demo.avi'
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'), 2, (48, 32))
    if not writer.isOpened():
        raise unittest.SkipTest('MJPEG encoder unavailable')
    try:
        for index in range(813):
            writer.write(np.full((32, 48, 3), index % 250, dtype=np.uint8))
    finally:
        writer.release()
    return path


class ReviewFileTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = create_export(temp.name)
        self.original = self.path.read_bytes()
        self.doc = ReviewDocument(self.path)

    def test_half_open_multiple_ids_missing_and_partial(self):
        for ms in (390000, 394999):
            self.assertEqual([row.target for row in self.doc.rows_at(ms)], ['1', '2'])
        self.assertEqual(self.doc.rows_at(395000)[0].target, '2')
        self.assertEqual(self.doc.rows_at(404000), ())
        tail = self.doc.rows_at(406000)[0]
        self.assertTrue(tail.partial)
        self.assertEqual(self.doc.value(tail, 'emotion'), 2)

    def test_legacy_partial_bad_schema_and_pairing(self):
        self.assertFalse(pairing_warnings('demo.avi', self.doc, 406500))
        self.assertTrue(pairing_warnings('demo.avi', self.doc, 402000))
        with self.assertRaisesRegex(ValueError, '重新選擇'):
            pairing_warnings('other.avi', self.doc, 406500)
        self.assertTrue(pairing_warnings('demo.avi', ReviewDocument(create_export(self.path.parent, 'renamed.csv')), 406500))
        bad = self.path.parent / 'invalid.csv'
        bad.write_text('emotion,negative_action\n1,0\n', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, '欄位不符'):
            ReviewDocument(bad)

    def test_csv_only_changes_selected_row_and_field(self):
        row = self.doc.rows_at(392000)[0]
        self.doc.set_value(row, 'emotion', 0)
        self.assertEqual(self.doc.save(), [self.path])
        corrected = self.path.read_bytes()
        self.assertEqual(corrected, self.original.replace(b'390,395,1,1,1,0,1', b'390,395,1,1,0,0,1'))
        backups = list(self.path.parent.glob('*.backup-*.csv.bak'))
        self.assertEqual(len(backups), 1)
        self.assertEqual(backups[0].read_bytes(), self.original)
        self.assertFalse(self.doc.notes_path.exists())

    def test_no_write_after_revert_or_blank_bookmark(self):
        row = self.doc.rows_at(390000)[0]
        self.doc.set_value(row, 'emotion', 0)
        self.doc.set_value(row, 'emotion', 1)
        self.doc.bookmarks.append(Bookmark(392400, '  '))
        timestamp = self.path.stat().st_mtime_ns
        self.assertEqual(self.doc.save(), [])
        self.assertEqual(self.path.stat().st_mtime_ns, timestamp)
        self.assertEqual(self.path.read_bytes(), self.original)
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    def test_only_notes_round_trip_then_remove_last(self):
        stamp = self.path.stat().st_mtime_ns
        note = Bookmark(392400, '確認為中性\n第二行　🙂\u2028第三行')
        self.doc.bookmarks.extend((note, Bookmark(395001)))
        self.assertEqual(self.doc.save(), [self.doc.notes_path])
        self.assertEqual(self.path.stat().st_mtime_ns, stamp)
        self.assertIn('00:06:32.400', self.doc.notes_path.read_text(encoding='utf-8-sig'))
        reloaded = ReviewDocument(self.path)
        self.assertEqual(reloaded.bookmarks, [note])
        reloaded.bookmarks.clear()
        reloaded.save()
        self.assertFalse(self.doc.notes_path.exists())
        self.assertEqual(self.path.read_bytes(), self.original)

    def test_failed_replace_keeps_edits_for_retry(self):
        row = self.doc.rows_at(390000)[0]
        self.doc.set_value(row, 'emotion', 0)
        with patch.object(Path, 'replace', side_effect=PermissionError('file locked')):
            with self.assertRaisesRegex(OSError, 'Excel'):
                self.doc.save()
        self.assertTrue(self.doc.dirty)
        self.assertEqual(self.doc.value(row, 'emotion'), 0)
        self.assertEqual(self.path.read_bytes(), self.original)
        self.assertEqual(self.doc.save(), [self.path])
        self.assertFalse(self.doc.dirty)

    def test_external_changes_and_second_file_failure_are_recoverable(self):
        row = self.doc.rows_at(390000)[0]
        self.doc.set_value(row, 'emotion', 0)
        self.path.write_bytes(self.original + b'\r\n')
        with self.assertRaisesRegex(OSError, '外部變更'):
            self.doc.save()
        self.assertTrue(self.doc.dirty)
        self.path.write_bytes(self.original)
        self.doc.bookmarks.append(Bookmark(392000, '註記'))
        self.doc.notes_path.write_bytes(b'Created externally')
        with self.assertRaisesRegex(OSError, 'CSV 已儲存'):
            self.doc.save()
        self.assertFalse(self.doc.edits)
        self.assertTrue(self.doc.dirty)
        self.doc.notes_path.unlink()
        self.assertEqual(self.doc.save(), [self.doc.notes_path])


class ReviewPlaybackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.video = create_video(temp.name)
        cls.path = create_export(temp.name)

    def test_decoder_seek_at_boundary_forward_backward_and_tail(self):
        video = ReviewVideo(self.video)
        self.addCleanup(video.close)
        self.assertEqual(video.duration_ms, 406500)
        self.assertEqual(video.read_next().milliseconds, 0)
        self.assertEqual(video.seek(395000).index, 790)
        self.assertEqual(video.seek(394500).milliseconds, 394500)
        self.assertEqual(video.read_next().milliseconds, 395000)
        self.assertEqual(video.seek(406499).milliseconds, 406000)
        self.assertIsNone(video.read_next())
        self.assertEqual(video.seek(0).index, 0)

    def test_tk_timeline_seek_row_selection_and_empty_range(self):
        import tkinter as tk
        from ui_app import AnalysisApp
        try:
            root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(str(exc))
        root.attributes('-alpha', 0.0)
        self.addCleanup(root.destroy)
        main = AnalysisApp(root)
        main.review_button.invoke()
        app = main.reviewer
        app.window.attributes('-alpha', 0.0)
        with patch('review_ui.messagebox.showerror', side_effect=AssertionError('Unexpected open failure')), \
                patch('review_ui.messagebox.askyesno', side_effect=AssertionError('Unexpected pairing warning')):
            self.assertTrue(app.open_files(self.video, self.path))
        self.addCleanup(app.video.close)
        root.update()
        self.assertIn('demo.avi', app.file_label['text'])
        self.assertIn('沒有 CSV 紀錄', app.row_label['text'])
        self.assertGreater(app.timeline.winfo_width(), 600)
        app.timeline_click(SimpleNamespace(x=round(app.time_to_x(392500)), y=41))
        self.assertEqual(app.position, 390000)
        self.assertTrue(app.fields['emotion'].instate(['disabled']))
        app.row_menu.current(0)
        app.select_row()
        app.fields['emotion'].current(0)
        app.apply_value('emotion')
        self.assertEqual(app.doc.value(app.window_rows[0], 'emotion'), 0)
        self.assertEqual(app.doc.value(app.window_rows[1], 'emotion'), 2)
        app.revert_row()
        self.assertFalse(app.doc.dirty)
        app.change_window(1)
        self.assertEqual(app.position, 395000)
        app.jump_to(394500)
        app.toggle_play()
        app.window.after_cancel(app.timer)
        app.timer = None
        app.queue_next_frame()
        app.pause()
        self.assertEqual(app.position, 394500)
        self.assertEqual(app.pending_frame.milliseconds, 395000)
        app.toggle_play()
        app.window.after_cancel(app.timer)
        app.play_frame()
        self.assertTrue(app.playing)
        self.assertEqual(app.position, 395000)
        app.pause()
        app.timeline_click(SimpleNamespace(x=round(app.time_to_x(402200)), y=65))
        self.assertGreaterEqual(app.position, 400000)
        self.assertLess(app.position, 405000)
        self.assertTrue(app.fields['emotion'].instate(['disabled']))
        app.change_window(1)
        self.assertEqual(app.position, 405000)
        self.assertIn('不完整窗口', app.row_label['text'])
        self.assertEqual(app.fields['emotion'].get(), '未偵測')
        app.doc.bookmarks.append(Bookmark(392500, '第二個影格'))
        app.refresh_marks(app.doc.bookmarks[0])
        app.jump_mark()
        self.assertEqual(app.position, 392500)
        with patch('review_ui.messagebox.askyesnocancel', return_value=None):
            self.assertFalse(main.close_reviewer())
        self.assertTrue(app.window.winfo_exists())
        self.assertTrue(app.doc.dirty)
        app.doc.bookmarks.clear()
        self.assertTrue(main.close_reviewer())
