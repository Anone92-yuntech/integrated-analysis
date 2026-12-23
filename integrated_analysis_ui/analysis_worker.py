"""Ordered analysis on one worker; the Tk thread only displays latest previews."""
from __future__ import annotations

import csv
from datetime import datetime
import json
import math
from pathlib import Path
from queue import Empty, Queue
import sys
from tempfile import NamedTemporaryFile
from threading import Event, Thread
import traceback
from uuid import uuid4

from overall import Thresholds, WindowTotals
from status_model import CSV_FIELDS, compact_row, indicators
from video_archive import move_without_replacement, prepare_video

ROOT = Path(__file__).resolve().parent
CORE = ROOT.parent if (ROOT.parent / 'integrated_app.py').is_file() else ROOT.parent / 'integrated_analysis'
EMOTION_MODEL_SETTINGS = ROOT / 'emotion_model.local.json'
TOY_MODEL_SETTINGS = ROOT / 'toy_model.local.json'
DEFAULT_EMOTION_MODEL = CORE / 'models' / 'dan_semi_round2_seed43.pth'
DEFAULT_TOY_MODEL = CORE / 'models' / 'toy_semisupervised_round3.pt'
MODES = ('preview', 'overlay', 'background')
PROGRESS_KEYS = ('timestamp', 'duration', 'frame_index', 'processed_frames', 'total_frames')


def read_model_override(settings, label):
    try:
        config = json.loads(settings.read_text(encoding='utf-8-sig'))
    except FileNotFoundError:
        return None
    except (ValueError, OSError) as exc:
        raise ValueError(f'無法讀取{label}模型設定「{settings.name}」：{exc}') from exc
    weights = config.get('weights') if isinstance(config, dict) else None
    if not isinstance(weights, str) or not weights.strip():
        raise ValueError(f'{label}模型設定「{settings.name}」須提供 weights 檔案路徑。')
    return (settings.parent / Path(weights.strip()).expanduser()).resolve(), config


def configured_emotion_model(default=DEFAULT_EMOTION_MODEL, settings=EMOTION_MODEL_SETTINGS):
    override = read_model_override(settings, '表情')
    if override is None:
        return default, True
    weights, config = override
    average = config.get('exponential_average', False)
    if not isinstance(average, bool):
        raise ValueError(f'表情模型設定「{settings.name}」的 exponential_average 須為布林值。')
    return weights, average


def configured_toy_model(default=DEFAULT_TOY_MODEL, settings=TOY_MODEL_SETTINGS):
    override = read_model_override(settings, '玩具')
    if override is None:
        return default, 0.44
    weights, config = override
    confidence = config.get('confidence')
    if type(confidence) not in (int, float) or not 0 <= confidence <= 1:
        raise ValueError(f'玩具模型設定「{settings.name}」的 confidence 須為 0 至 1 的數值。')
    return weights, confidence


class DiscardStream:
    """Use the core aggregator without producing its detailed diagnostic CSV."""
    def write(self, value):
        return len(value)

    def flush(self):
        pass


class Backend:
    def __init__(self, path, status):
        self.capture = self.reader = self.analyzer = self.pipeline = None
        self.last = None
        self.last_time = None
        self.index = 0
        self.mode = 'preview'
        self.args = None
        self.emotion_average = None
        try:
            status('正在載入偵測模型…')
            sys.path.insert(0, str(CORE)) if str(CORE) not in sys.path else None
            import integrated_app as core
            self.core = core
            self.args = args = core.parse_args([])
            args.emotion_model, exponential_average = configured_emotion_model()
            args.toy_model, toy_confidence = configured_toy_model()
            for model in (args.toy_model, args.emotion_model, args.pose_model, args.detector_model):
                if not model.is_file():
                    raise FileNotFoundError(f'找不到模型：{model}')
            self.capture = core.cv2.VideoCapture(str(path))
            if not self.capture.isOpened():
                raise OSError('無法開啟影片，請確認檔案格式或檔案是否損毀。')
            fps = self.capture.get(core.cv2.CAP_PROP_FPS)
            self.fps = fps if math.isfinite(fps) and fps > 0 else 30.0
            frames = self.capture.get(core.cv2.CAP_PROP_FRAME_COUNT)
            self.total_frames = round(frames) if math.isfinite(frames) and frames > 0 else 0
            self.duration = self.total_frames / self.fps
            pc = core.PipelineConfig(init_seconds=args.init_seconds, min_samples=args.min_samples,
                landmark_confidence=args.landmark_confidence, auto_reset_seconds=0.0,
                retain_target_on_loss=False, pose_recovery_seconds=args.pose_recovery_seconds,
                pose_reselect_seconds=args.pose_reselect_seconds,
                posture_hold_seconds=args.posture_hold_seconds,
                posture_head_height_only=args.posture_head_height_only,
                posture_use_toy_board=args.posture_use_toy_board,
                posture_toy_board_tolerance=args.posture_toy_board_tolerance,
                partial_table_rest=args.partial_table_rest, require_posture_landmarks=False)
            self.table_rest_min_frames = 1 if pc.posture_use_toy_board or pc.posture_head_height_only else 5
            sc = core.SeatConfig(baseline_seconds=args.seat_baseline_seconds,
                max_displacement_ratio=args.seat_max_displacement_ratio,
                coverage_threshold=args.seat_coverage_threshold,
                departure_seconds=args.seat_departure_seconds,
                reselect_iou_min=args.seat_reselect_iou_min,
                reselect_iou_max=args.seat_reselect_iou_max,
                reselect_seconds=args.seat_reselect_seconds,
                reselect_average_seconds=args.seat_reselect_average_seconds,
                tracking_loss_seconds=args.seat_tracking_loss_seconds,
                confidence=args.landmark_confidence)
            self.emotion = core.DanEmotionPredictor(args.emotion_model, device=args.device)
            if exponential_average:
                from emotion_inference import ExponentialEmotionAverage
                self.emotion_average = ExponentialEmotionAverage()
            self.toy = core.YOLO(str(args.toy_model))
            self.toy.to(str(self.emotion.device))
            self.detector = core.PersonDetector(args.detector_model, args.detector_device,
                                                backend=args.detector_backend)
            self.pipeline = core.TrackingPipeline(self.detector, args.pose_model, self.fps, pc)
            self.analyzer = core.AttentionAnalyzer(self.toy, self.pipeline, self.fps,
                iou_threshold=args.toy_iou_threshold, parallel_inference=args.parallel_inference,
                landmark_backend=args.landmark_backend, toy_confidence=toy_confidence)
            self.engine = core.BehaviorEngine(core.build_motion_config(args), sc)
            self.reader = core.OrderedFrameReader(self.capture, prefetch=args.prefetch_frames,
                max_size=(1920, 1080) if args.input_resolution == '1080p' else None)
            status('正在追蹤受試者…')
        except BaseException:
            self.close()
            raise

    def step(self):
        ok, frame, timestamp = self.reader.read()
        if not ok:
            return None
        if (not math.isfinite(timestamp) or timestamp < 0 or
                self.last_time is not None and timestamp <= self.last_time):
            timestamp = self.index * 1000 / self.fps
        timestamp = max(0 if self.last_time is None else self.last_time + 1, round(timestamp))
        attention = self.analyzer.process(frame, timestamp, self.index)
        analysis = attention.tracking
        behavior = self.engine.update(analysis, frame.shape, toy_trigger=attention.playing,
            mediapipe_detected=analysis.pose is not None and analysis.state != 'uncertain')
        emotion = self.emotion.process(frame, attention)
        if self.emotion_average is not None:
            emotion = self.emotion_average.update(emotion, self.index,
                (analysis.target_id, analysis.selection_generation))
        packet = dict(image=None, frame_index=self.index, processed_frames=self.index + 1,
            total_frames=self.total_frames, timestamp=timestamp / 1000, duration=self.duration,
            observation=(timestamp, analysis.target_id, analysis.selection_generation,
                         attention.playing, emotion.label, behavior.statuses, self.index))
        if self.mode != 'background':
            from inspection_overlay import render_preview, recent_contact_boxes
            self.last = (attention, behavior, frame.shape, timestamp, self.index)
            history_boxes = (recent_contact_boxes(self.analyzer, attention, timestamp)
                             if self.mode == 'overlay' and attention.playing else ())
            packet.update(image=render_preview(frame, attention, behavior, emotion, self.mode,
                              self.args.landmark_confidence, history_boxes=history_boxes),
                processing_size=(frame.shape[1], frame.shape[0]), target_id=analysis.target_id,
                track_ids=tuple(track.track_id for track in analysis.tracks if track.observed),
                indicators=indicators(emotion.label, attention.playing, behavior.statuses))
        self.index += 1
        self.last_time = timestamp
        return packet

    def command(self, command, value=None):
        if self.mode == 'background':
            return '背景模式不提供影像操作。', False
        if self.last is None:
            return '請等待第一個有效畫面。', False
        attention, _, shape, timestamp, frame_index = self.last
        if command == 'select':
            if value not in [t.track_id for t in attention.tracking.tracks if t.observed]:
                return '此 ID 目前沒有有效人物框，請重新選擇。', False
            self.analyzer.select_target(value)
            self.engine.reset()
            if self.emotion_average is not None:
                self.emotion_average.reset()
            return f'已選擇人物 ID {value}，等待下一個畫面。', True
        if command == 'reselect':
            self.analyzer.reset_selection()
            self.engine.reset()
            if self.emotion_average is not None:
                self.emotion_average.reset()
            return '已重新選人，固定量測基準仍保留。', True
        if command == 'cancel_seat':
            self.engine.clear_seat(timestamp)
            return '已取消座位，可於接下來 10 秒影片時間內手動框選。', True
        if command == 'seat':
            token, roi = value
            if token != frame_index:
                return '畫面已變動，請暫停後重新框選。', False
            if self.engine.set_seat_roi(roi, timestamp, shape):
                return '已設定座位，按「繼續偵測」恢復。', True
            return '框選未生效，請先取消座位，再於 10 秒影片時間內框選。', False
        return '未知操作。', False

    def close(self):
        # Close all resources even if one graph raises during teardown.
        errors = []
        for name in ('reader', 'analyzer', 'pipeline', 'capture'):
            value = getattr(self, name, None)
            if value is None or name == 'pipeline' and self.analyzer is not None:
                continue
            try:
                value.release() if name == 'capture' else value.close()
            except BaseException as exc:
                errors.append(exc)
        self.reader = self.analyzer = self.pipeline = self.capture = None
        if errors:
            raise errors[0]


class CompactExport:
    def __init__(self, directory, video, *, table_rest_min_frames=1, archived=False):
        sys.path.insert(0, str(CORE)) if str(CORE) not in sys.path else None
        from window_log import WindowLog
        self.path = self.stream = self.writer = None
        self.staged_path = self.final_path = None
        self.totals = WindowTotals()
        self.logger = WindowLog(DiscardStream(), table_rest_min_frames=table_rest_min_frames)
        if directory is not None:
            if archived:
                self.final_path = directory / video.with_suffix('.csv').name
                self.stream = NamedTemporaryFile(mode='w', dir=directory, prefix='.analysis-',
                    suffix='.tmp', delete=False, encoding='utf-8-sig', newline='')
                self.staged_path = Path(self.stream.name)
            else:
                directory.mkdir(parents=True, exist_ok=True)
                stamp = datetime.now().strftime('%Y%m%d_%H%M%S') + '_' + uuid4().hex[:6]
                self.path = directory / f'{video.stem}_{stamp}_results.csv'
                self.stream = self.path.open('x', encoding='utf-8-sig', newline='')
            self.writer = csv.DictWriter(self.stream, fieldnames=CSV_FIELDS)
            try:
                self.writer.writeheader()
            except BaseException:
                self.stream.close()
                self.discard()
                raise

    def _write(self, rows):
        if rows:
            compact = [compact_row(row) for row in rows]
            if self.writer is not None:
                self.writer.writerows(compact)
                self.stream.flush()
            self.totals.add_window(compact)
            self.logger.rows.clear()

    def add(self, observation):
        timestamp, target, generation, playing, emotion, statuses, index = observation
        self._write(self.logger.add(timestamp, target, generation, playing, emotion,
                                   statuses, source_frame_index=index))

    def close(self, endpoint):
        try:
            self._write(self.logger.finish(endpoint))
        finally:
            if self.stream is not None:
                self.stream.close()

    def publish(self):
        move_without_replacement(self.staged_path, self.final_path)
        self.staged_path, self.path = None, self.final_path

    def discard(self):
        if self.staged_path is not None:
            self.staged_path.unlink(missing_ok=True)


def write_summary(csv_path, judgments):
    destination = csv_path.with_suffix('.txt')
    staged = None
    try:
        with NamedTemporaryFile(mode='w', dir=destination.parent, prefix='.summary-',
                                suffix='.tmp', delete=False, encoding='utf-8') as file:
            staged = Path(file.name)
            motivation, stress = judgments
            file.write(f'動機：{motivation}\n壓力：{stress}\n')
        move_without_replacement(staged, destination)
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)
    return destination


class SessionWorker(Thread):
    def __init__(self, path, *, save=False, output=None, backend_factory=Backend,
                 max_frames=None, mode='preview', archive=False, thresholds=None):
        super().__init__(name='analysis-session', daemon=False)
        if mode not in MODES:
            raise ValueError(f'Unknown display mode: {mode}')
        self.mode = mode
        self.path = Path(path)
        self.archive = archive
        self.thresholds = thresholds if thresholds is not None else Thresholds.load()
        self.save = archive or save or mode == 'background'
        self.output = self.path.absolute().parent if output is None else Path(output)
        self.backend_factory, self.max_frames = backend_factory, max_frames
        self.stop_requested, self.paused = Event(), Event()
        self.commands, self.events = Queue(), Queue()
        self.preview = Queue(maxsize=1)
        self.backend = None

    def notify(self, text):
        self.events.put(('status', text))

    def publish(self, packet):
        # Only display snapshots may be superseded; every frame is still analyzed.
        try:
            self.preview.get_nowait()
        except Empty:
            pass
        self.preview.put_nowait(packet)

    def run(self):
        export, count, endpoint = None, 0, None
        error, progress, eof = None, None, False
        try:
            if self.stop_requested.is_set():
                return
            if self.archive:
                self.notify('正在整理影片資料夾…')
                self.path = prepare_video(self.path)
                self.output = self.path.parent
                self.events.put(('video_path', self.path))
                if self.stop_requested.is_set():
                    return
            self.backend = self.backend_factory(self.path, self.notify)
            self.backend.mode = self.mode
            if not self.stop_requested.is_set():
                export = CompactExport(self.output if self.save else None, self.path,
                    table_rest_min_frames=getattr(self.backend, 'table_rest_min_frames', 1), archived=self.archive)
            while not self.stop_requested.is_set():
                while True:
                    try:
                        name, value = self.commands.get_nowait()
                    except Empty:
                        break
                    text, invalidated = self.backend.command(name, value)
                    if invalidated:
                        self.events.put(('invalidate', None))
                    self.notify(text)
                if self.paused.is_set():
                    self.events.put(('paused', None)) if not getattr(self, '_announced_pause', False) else None
                    self._announced_pause = True
                    self.stop_requested.wait(0.05)
                    continue
                self._announced_pause = False
                packet = self.backend.step()
                if packet is None:
                    if not count:
                        raise OSError('影片中沒有可解碼的畫面。')
                    expected = getattr(self.backend, 'total_frames', 0)
                    if self.archive and count < expected:
                        raise OSError(f'影片提前結束或解碼失敗，只讀取 {count}/{expected} 幀。')
                    eof = True
                    break
                if export is not None:
                    export.add(packet['observation'])
                endpoint = packet['timestamp'] + 1 / self.backend.fps
                count += 1
                progress = {key: packet[key] for key in PROGRESS_KEYS if key in packet}
                if self.mode == 'background':
                    self.publish(dict(progress, image=None))
                else:
                    self.publish(packet)
                if self.max_frames is not None and count >= self.max_frames:
                    break
        except BaseException as exc:
            error = f'{type(exc).__name__}: {exc}'
            traceback.print_exc()
        finally:
            for cleanup in ((lambda: export.close(endpoint)) if export is not None else None,
                            self.backend.close if self.backend is not None else None):
                if cleanup is not None:
                    try:
                        cleanup()
                    except BaseException as exc:
                        error = error or f'{type(exc).__name__}: {exc}'
                        traceback.print_exc()
            self.backend = None
            completed = eof and error is None and not self.stop_requested.is_set()
            judgments = summary = summary_warning = None
            if self.archive and export is not None:
                try:
                    if completed:
                        export.publish()
                except OSError as exc:
                    error, completed = f'無法發布 CSV：{exc}', False
                finally:
                    try:
                        export.discard()
                    except OSError as exc:
                        error = error or f'無法清除暫存 CSV：{exc}'
            if completed and export is not None:
                judgments = export.totals.judgments(self.thresholds)
                if self.archive and export.path is not None:
                    try:
                        summary = write_summary(export.path, judgments)
                    except OSError as exc:
                        summary_warning = f'無法儲存摘要 TXT：{exc}'
            self.events.put(('done', dict(error=error, frames=count,
                completed=completed, progress=progress, video_path=self.path,
                stopped=self.stop_requested.is_set() and not completed,
                output=str(export.path) if export and export.path else None,
                totals=export.totals if export else None, judgments=judgments,
                summary=str(summary) if summary else None, summary_warning=summary_warning)))
