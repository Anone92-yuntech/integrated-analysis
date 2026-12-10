"""Event-based overlap, same-frame barriers, exception cleanup and ordered decode."""
from threading import Event, Thread, get_ident
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch
from pathlib import Path
import tempfile
import json
import unittest

import cv2
import numpy as np

from attention_engine import AttentionAnalyzer
from frame_reader import OrderedFrameReader
from ocsort_adapter import OCSortTracker
import integrated_app as app


class Pipeline:
    def __init__(self):
        self.calls = []
        self.detector = NS(detect=Mock(side_effect=lambda frame: np.array([[int(frame[0,0,0])]])))
        self.on_cpu = lambda: None
        self.close = Mock()

    def process(self, frame, timestamp, index, *, detections=None):
        if detections is None:
            detections = self.detector.detect(frame)
        self.calls.append((timestamp, index, int(detections[0,0])))
        self.on_cpu()
        return NS(tracks=[], target_id=None, pose=None, state='waiting', detail='waiting')


class Toys:
    def __init__(self):
        self.on_infer = lambda: None
        self.calls = []
    def __call__(self, frame, verbose=False):
        self.calls.append((int(frame[0,0,0]), get_ident()))
        self.on_infer()
        value = int(frame[0,0,0])
        return [NS(boxes=[NS(xyxy=np.asarray([[value,value,value+5,value+5]],dtype=float))])]


class ParallelInferenceTests(unittest.TestCase):
    def test_two_videos_keep_separate_ocsort_id_sequences(self):
        first, second = OCSortTracker(30), OCSortTracker(30)
        single = np.array([[10, 12, 40, 60, .9]])
        two_people = np.array([[10, 12, 40, 60, .9], [60, 25, 90, 70, .9]])
        for tracker in (first, second):
            self.assertEqual([track.track_id for track in tracker.update(single, (100, 100), 0)], [1])
        second.reset()
        self.assertEqual([track.track_id for track in first.update(two_people, (100, 100), 33)], [1, 2])
        self.assertEqual([track.track_id for track in second.update(single, (100, 100), 0)], [1])

    def make(self, parallel=True):
        pipeline, toy = Pipeline(), Toys()
        analyzer = AttentionAnalyzer(toy, pipeline, 30, parallel_inference=parallel)
        self.addCleanup(analyzer.close)
        return analyzer, pipeline, toy

    def frame(self, value=1):
        return np.full((40,60,3),value,dtype=np.uint8)

    def test_cpu_and_toy_really_overlap_and_person_runs_once(self):
        analyzer, pipeline, toy = self.make()
        toy_entered, cpu_entered = Event(), Event()
        def infer():
            toy_entered.set()
            self.assertTrue(cpu_entered.wait(2))
        def cpu():
            self.assertTrue(toy_entered.wait(2))
            cpu_entered.set()
        toy.on_infer, pipeline.on_cpu = infer, cpu
        result = analyzer.process(self.frame(), 100, 3)
        self.assertEqual(result.toy_boxes, [[1,1,6,6]])
        self.assertEqual(pipeline.calls, [(100,3,1)])
        pipeline.detector.detect.assert_called_once()
        self.assertNotEqual(toy.calls[0][1], get_ident())

    def test_process_cannot_return_until_same_frame_toy_is_ready(self):
        analyzer, pipeline, toy = self.make()
        cpu_entered, release, done = Event(), Event(), Event()
        pipeline.on_cpu = cpu_entered.set
        toy.on_infer = lambda: self.assertTrue(release.wait(2))
        results, errors = [], []
        def process():
            try: results.append(analyzer.process(self.frame(2), 100, 4))
            except BaseException as exc: errors.append(exc)
            finally: done.set()
        thread = Thread(target=process)
        thread.start()
        try:
            self.assertTrue(cpu_entered.wait(2))
            self.assertFalse(done.is_set())
        finally:
            release.set(); thread.join(3)
        self.assertFalse(thread.is_alive())
        self.assertFalse(errors, errors)
        self.assertEqual(results[0].toy_boxes, [[2,2,7,7]])

    def test_no_stale_results_or_extra_person_calls_between_frames(self):
        analyzer, pipeline, toy = self.make()
        for index in range(1,8):
            source = self.frame(index)
            before = source.copy()
            result = analyzer.process(source, index*100, index)
            self.assertEqual(result.toy_boxes, [[index,index,index+5,index+5]])
            np.testing.assert_array_equal(source, before)
        self.assertEqual(pipeline.detector.detect.call_count,7)
        self.assertEqual([v[0] for v in toy.calls],list(range(1,8)))
        self.assertEqual(len({v[1] for v in toy.calls}),1)

    def test_sequential_fallback_uses_same_results_on_caller(self):
        analyzer, pipeline, toy = self.make(False)
        result = analyzer.process(self.frame(), 100, 0)
        self.assertEqual(result.toy_boxes, [[1,1,6,6]])
        self.assertEqual(toy.calls[0][1],get_ident())
        pipeline.detector.detect.assert_called_once()

    def test_toy_exception_propagates_and_close_is_idempotent(self):
        analyzer, pipeline, toy = self.make()
        toy.on_infer = Mock(side_effect=RuntimeError('toy inference failed'))
        with self.assertRaisesRegex(RuntimeError,'toy inference failed'):
            analyzer.process(self.frame(), 100)
        analyzer.close(); analyzer.close()
        pipeline.close.assert_called_once()
        with self.assertRaisesRegex(RuntimeError,'closed'):
            analyzer.process(self.frame(),200)

    def test_cpu_error_joins_toy_and_preserves_primary_error(self):
        analyzer, pipeline, toy = self.make()
        cpu_entered, release, finished, done = Event(), Event(), Event(), Event()
        def cpu():
            cpu_entered.set()
            raise ValueError('primary pose error')
        def infer():
            self.assertTrue(release.wait(2))
            finished.set()
            raise RuntimeError('secondary toy error')
        pipeline.on_cpu, toy.on_infer = cpu, infer
        errors=[]
        def process():
            try: analyzer.process(self.frame(),100)
            except BaseException as exc: errors.append(exc)
            finally: done.set()
        thread=Thread(target=process); thread.start()
        try:
            self.assertTrue(cpu_entered.wait(2))
            self.assertFalse(done.is_set())
            pipeline.close.assert_not_called()
        finally:
            release.set(); thread.join(3)
        self.assertTrue(finished.is_set())
        self.assertIsInstance(errors[0],ValueError)
        self.assertEqual(str(errors[0]),'primary pose error')


class Capture:
    def __init__(self,count=5):
        self.index=0
        self.count=count
        self.before_read=lambda:None
        self.second=Event()
    def read(self):
        self.before_read()
        if self.index==self.count: return False,None
        value=self.index; self.index+=1
        if self.index==2: self.second.set()
        return True,np.full((2,2,3),value,dtype=np.uint8)
    def get(self,prop):
        assert prop==cv2.CAP_PROP_POS_MSEC
        return (self.index-1)*100.


class FrameReaderTests(unittest.TestCase):
    def test_timestamp_belongs_to_consumed_frame_despite_next_decode(self):
        capture=Capture()
        with OrderedFrameReader(capture) as reader:
            success,frame,timestamp=reader.read()
            self.assertTrue(capture.second.wait(2))
            self.assertTrue(success)
            self.assertEqual(int(frame[0,0,0]),0)
            self.assertEqual(timestamp,0)
            self.assertEqual(capture.get(cv2.CAP_PROP_POS_MSEC),100)

    def test_all_frames_keep_order_and_same_timestamps_in_both_modes(self):
        for prefetch in (True,False):
            with self.subTest(prefetch=prefetch), OrderedFrameReader(Capture(),prefetch=prefetch) as reader:
                rows=[]
                while True:
                    success,frame,timestamp=reader.read()
                    if not success: break
                    rows.append((int(frame[0,0,0]),timestamp))
                self.assertEqual(rows,[(i,i*100.) for i in range(5)])

    def test_decode_failure_never_returns_cached_frame(self):
        capture=Capture()
        with OrderedFrameReader(capture) as reader:
            self.assertTrue(reader.read()[0])
            # Allow the one pending frame, then fail the subsequent decode.
            def fail(): raise OSError('decode failed')
            capture.before_read=fail
            try:
                reader.read()
            except OSError:
                pass
            with self.assertRaisesRegex(OSError,'decode failed'):
                reader.read()

    def test_close_waits_for_pending_capture_access_before_release(self):
        capture=Capture()
        entered,release,closed=Event(),Event(),Event()
        def read():
            if capture.index==1:
                entered.set()
                self.assertTrue(release.wait(2))
        capture.before_read=read
        reader=OrderedFrameReader(capture)
        reader.read()
        self.assertTrue(entered.wait(2))
        thread=Thread(target=lambda:(reader.close(),closed.set()))
        thread.start()
        try: self.assertFalse(closed.is_set())
        finally: release.set(); thread.join(3)
        self.assertTrue(closed.is_set())
        reader.close()
        with self.assertRaisesRegex(RuntimeError,'closed'): reader.read()

    def test_boolean_settings_and_cli_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'settings.json'
            path.write_text(json.dumps({'parallel_inference':True,'prefetch_frames':True}))
            args=app.parse_args(['--settings',str(path),'--no-parallel-inference','--no-prefetch-frames'])
            self.assertFalse(args.parallel_inference)
            self.assertFalse(args.prefetch_frames)
            path.write_text(json.dumps({'parallel_inference':'true'}))
            with patch('sys.stderr'),self.assertRaises(SystemExit):
                app.parse_args(['--settings',str(path)])


if __name__=='__main__': unittest.main()
