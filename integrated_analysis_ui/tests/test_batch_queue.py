from pathlib import Path
from queue import Queue
import sys
from threading import Event
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from batch_queue import BackgroundBatch
from host_load import HostLoad


class FakeWorker:
    def __init__(self, path, *, mode, archive, thresholds):
        self.path, self.mode, self.archive = path, mode, archive
        self.thresholds = thresholds
        self.preview, self.events = Queue(), Queue()
        self.stop_requested = Event()
        self.started = False

    def start(self):
        self.started = True

    def finish(self, *, error=None, stopped=False):
        self.events.put(('done', {'progress': {'processed_frames': 80, 'total_frames': 100},
            'output': str(self.path.with_suffix('.csv')) if not (error or stopped) else None,
            'completed': not error and not stopped, 'error': error, 'stopped': stopped}))


class FakeMonitor:
    def __init__(self):
        self.load = HostLoad(30, 40, 50)
        self.closed = False

    def read(self):
        return self.load

    def close(self):
        self.closed = True


class BackgroundBatchTests(unittest.TestCase):
    def setUp(self):
        self.now = 0.0
        self.reset_batch()

    def reset_batch(self):
        self.monitor = FakeMonitor()
        self.batch = BackgroundBatch(worker_factory=FakeWorker, monitor_factory=lambda: self.monitor,
                                     clock=lambda: self.now)

    def tick(self, seconds, load=None):
        self.now = seconds
        if load is not None:
            self.monitor.load = load
        self.batch.poll()

    def add_jobs(self, count=8):
        return self.batch.add(f'{index}.mp4' for index in range(count))

    def test_success_and_failure_both_refill_one_slot_and_run_until_empty(self):
        first, second, third = self.batch.add(['a.mp4', 'b.mp4', 'c.mp4', 'b.mp4'])
        self.batch.start()
        self.assertEqual(list(self.batch.active), [first, second])
        self.assertTrue(all(worker.mode == 'background' and worker.archive and worker.started
                            for worker in self.batch.active.values()))
        fourth, = self.batch.add(['d.mov', 'a.mp4'])
        self.batch.active[first].preview.put({'processed_frames': 43, 'total_frames': 200})
        self.batch.active[second].finish(error='Corrupted video')
        self.batch.poll()
        self.assertEqual(list(self.batch.active), [first, third])
        self.assertEqual(self.batch.jobs[first].progress['processed_frames'], 43)
        self.assertEqual(self.batch.jobs[second].state, 'error')
        self.batch.active[third].finish()
        self.batch.poll()
        self.assertEqual(list(self.batch.active), [first, fourth])
        self.assertEqual(self.batch.jobs[third].state, 'complete')
        for worker in self.batch.active.values():
            worker.finish()
        self.batch.poll()
        self.assertFalse(self.batch.active or self.batch.pending or self.batch.running)
        self.assertTrue(self.monitor.closed)

    def test_stop_keeps_pending_and_resume_does_not_repeat_stopped_jobs(self):
        first, second, third, fourth = self.batch.add(['a.mp4', 'b.mp4', 'c.mp4', 'd.mp4'])
        self.batch.start()
        self.assertFalse(self.batch.remove(first))
        self.assertTrue(self.batch.remove(fourth))
        self.batch.stop()
        for worker in self.batch.active.values():
            self.assertTrue(worker.stop_requested.is_set())
            worker.finish(stopped=True)
        self.batch.poll()
        self.assertEqual(list(self.batch.pending), [third])
        self.assertFalse(self.batch.active)
        self.assertEqual(self.batch.jobs[first].state, 'stopped')
        self.assertIsNone(self.batch.jobs[second].output)
        self.batch.start()
        self.assertEqual(list(self.batch.active), [third])

    def test_adds_one_route_per_interval_without_catching_up_missed_ticks(self):
        jobs = self.add_jobs()
        self.batch.start()
        self.assertEqual(tuple(self.batch.active), tuple(jobs[:2]))
        self.tick(9)
        self.assertEqual(self.batch.limit, 2)
        self.tick(10, HostLoad(90, 90, 90))
        self.assertEqual(tuple(self.batch.active), tuple(jobs[:3]))
        self.tick(40)
        self.assertEqual(tuple(self.batch.active), tuple(jobs[:4]))
        self.tick(49)
        self.assertEqual(self.batch.limit, 4)
        self.tick(50)
        self.assertEqual(tuple(self.batch.active), tuple(jobs[:5]))

    def test_each_resource_can_lock_limit_before_next_increase(self):
        for name, load in (('CPU', HostLoad(91, 30, 30)), ('GPU', HostLoad(30, 93, 30)),
                           ('記憶體', HostLoad(30, 30, 94))):
            with self.subTest(resource=name):
                self.now = 0
                self.reset_batch()
                self.add_jobs()
                self.batch.start()
                self.tick(8, load)
                self.tick(10, HostLoad(30, 30, 30))
                self.tick(30)
                self.assertEqual(self.batch.limit, 2)
                self.assertEqual(self.batch.locked_by[0][0], name)
                self.assertEqual(self.batch.host_load, HostLoad(30, 30, 30))
                self.batch.stop()

    def test_lock_applies_to_remaining_jobs_and_resets_for_next_batch(self):
        jobs = self.add_jobs(6)
        self.batch.start()
        self.tick(10)
        self.tick(11, HostLoad(34, 97, 57))
        self.assertEqual(self.batch.locked_by, (('GPU', 97),))
        self.batch.active[jobs[0]].finish()
        self.tick(20, HostLoad(15, 15, 15))
        self.assertEqual(tuple(self.batch.active), tuple(jobs[1:4]))
        for worker in self.batch.active.values():
            worker.finish()
        self.tick(31)
        self.assertEqual(tuple(self.batch.active), tuple(jobs[4:]))
        self.assertEqual(self.batch.limit, 3)
        for worker in self.batch.active.values():
            worker.finish()
        self.tick(40)
        self.assertTrue(self.monitor.closed)
        self.assertFalse(self.batch.running)
        self.monitor = FakeMonitor()
        self.batch.add(['new1.mp4', 'new2.mp4', 'new3.mp4'])
        self.batch.start()
        self.assertEqual(self.batch.limit, 2)
        self.assertFalse(self.batch.locked_by)
        self.tick(50)
        self.assertEqual(self.batch.limit, 3)

    def test_missing_measurement_holds_capacity_and_recovers_when_readable(self):
        self.add_jobs()
        self.batch.start()
        self.tick(10, HostLoad(30, None, 50))
        self.assertEqual(self.batch.limit, 2)
        self.assertFalse(self.batch.locked_by)
        self.tick(11, HostLoad(30, 30, 50))
        self.assertEqual(self.batch.limit, 3)

    def test_does_not_add_unused_capacity(self):
        self.add_jobs(2)
        self.batch.start()
        self.tick(10)
        self.tick(20)
        self.assertEqual(self.batch.limit, 2)
        self.assertEqual(len(self.batch.active), 2)
