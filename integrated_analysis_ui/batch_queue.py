"""Run independent background sessions with a resource-aware FIFO queue."""
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from queue import Empty
from time import monotonic

from analysis_worker import SessionWorker
from host_load import HostLoad, HostLoadMonitor
from overall import Thresholds
from video_archive import archived_path, folder_videos, path_key, retry_video


@dataclass
class BatchVideo:
    path: Path
    planned_path: Path
    video_path: Path | None = None
    state: str = 'waiting'
    progress: dict = field(default_factory=dict)
    message: str = ''
    output: str | None = None
    summary: str | None = None
    judgments: tuple[str, str] | None = None
    totals: object = None


class BackgroundBatch:
    INITIAL_LIMIT = 2
    INCREASE_INTERVAL = 10.0
    SAMPLE_INTERVAL = 1.0
    LOAD_LIMIT = 90.0

    def __init__(self, *, worker_factory=SessionWorker, monitor_factory=HostLoadMonitor, clock=monotonic):
        self.worker_factory = worker_factory
        self._monitor_factory = monitor_factory
        self._clock = clock
        self.jobs: dict[int, BatchVideo] = {}
        self.pending = deque()
        self.active = {}
        self.running = False
        self._next_id = 1
        self.limit = self.INITIAL_LIMIT
        self.host_load = HostLoad()
        self.locked_by = ()
        self._monitor = None
        self._next_sample = self._next_increase = 0.0

    def add_folder(self, directory):
        videos = folder_videos(directory)
        if not videos:
            raise ValueError('選取資料夾的第一層沒有支援的影片。')
        return self.add(videos)

    def retry(self, directory):
        return self.add([retry_video(directory)])

    def add(self, paths):
        existing = set()
        for job in self.jobs.values():
            if job.state not in ('error', 'stopped'):
                existing.add(path_key(job.path))
                if job.video_path is not None:
                    existing.add(path_key(job.video_path))
        added = []
        for path in paths:
            path = Path(path).absolute()
            source = path_key(path)
            if source in existing:
                continue
            planned = archived_path(path)
            existing.add(source)
            key = self._next_id
            self._next_id += 1
            self.jobs[key] = BatchVideo(path, planned)
            self.pending.append(key)
            added.append(key)
        self._check_collisions()
        if self.running:
            self._fill()
        return added

    def _check_collisions(self):
        by_folder = {}
        for key in (*self.active, *self.pending):
            folder = path_key(self.jobs[key].planned_path.parent)
            by_folder.setdefault(folder, []).append(key)
        for keys in by_folder.values():
            if len(keys) == 1:
                continue
            names = '、'.join(self.jobs[key].path.name for key in keys)
            for key in keys:
                if key not in self.active:
                    self.pending.remove(key)
                    self.jobs[key].state = 'error'
                    self.jobs[key].message = f'同名目標資料夾衝突（{names}）。請改名後重新加入。'

    def remove(self, key):
        if key not in self.pending:
            return False
        self.pending.remove(key)
        del self.jobs[key]
        return True

    def start(self, *, thresholds=None):
        if self.running or self.active or not self.pending:
            return
        self.thresholds = thresholds if thresholds is not None else Thresholds.load()
        self.limit = self.INITIAL_LIMIT
        self.host_load = HostLoad()
        self.locked_by = ()
        self._monitor = self._monitor_factory()
        now = self._clock()
        self._next_sample = now + self.SAMPLE_INTERVAL
        self._next_increase = now + self.INCREASE_INTERVAL
        self.running = True
        self._fill()

    def stop(self):
        self._end_run()
        for key, worker in self.active.items():
            self.jobs[key].message = '正在停止並儲存…'
            worker.stop_requested.set()

    def _end_run(self):
        self.running = False
        if self._monitor is not None:
            self._monitor.close()
            self._monitor = None

    def _sample_and_scale(self):
        now = self._clock()
        if now < self._next_sample:
            return
        self._next_sample = now + self.SAMPLE_INTERVAL
        self.host_load = self._monitor.read()
        if self.locked_by:
            return
        readings = self.host_load.readings()
        self.locked_by = tuple((name, value) for name, value in readings
                               if value is not None and value > self.LOAD_LIMIT)
        if self.locked_by or any(value is None for _, value in readings):
            return
        if now >= self._next_increase and self.pending and len(self.active) == self.limit:
            self.limit += 1
            self._next_increase = now + self.INCREASE_INTERVAL
            self._fill()

    def _fill(self):
        while self.running and self.pending and len(self.active) < self.limit:
            key = self.pending.popleft()
            job = self.jobs[key]
            try:
                worker = self.worker_factory(job.path, mode='background', archive=True, thresholds=self.thresholds)
                worker.start()
            except (OSError, RuntimeError, ValueError) as exc:
                job.state, job.message = 'error', str(exc)
                continue
            self.active[key] = worker
            job.state, job.message = 'running', '正在載入模型…'
        if not self.pending and not self.active:
            self._end_run()

    def poll(self):
        for key, worker in tuple(self.active.items()):
            job = self.jobs[key]
            try:
                job.progress = worker.preview.get_nowait()
            except Empty:
                pass
            while True:
                try:
                    event, value = worker.events.get_nowait()
                except Empty:
                    break
                if event == 'status' and self.running:
                    job.message = value
                if event == 'video_path':
                    job.video_path = value
                if event == 'done':
                    self._complete(job, value)
                    del self.active[key]
                    break
        self._fill()
        if self.running:
            self._sample_and_scale()

    @staticmethod
    def _complete(job, result):
        job.progress = result['progress'] or job.progress
        job.video_path = result.get('video_path', job.video_path)
        job.output = result['output']
        job.summary = result.get('summary')
        job.judgments = result.get('judgments')
        job.totals = result.get('totals')
        if result['error']:
            job.state, job.message = 'error', result['error']
        elif result['stopped']:
            job.state, job.message = 'stopped', '已停止，未發布正式 CSV。'
        elif result['completed'] and job.output:
            job.state, job.message = 'complete', '分析完成，已儲存 CSV。'
            if result.get('summary_warning'):
                job.message += '\n' + result['summary_warning']
        else:
            job.state, job.message = 'error', '分析未完整結束，未產生正式 CSV。'
