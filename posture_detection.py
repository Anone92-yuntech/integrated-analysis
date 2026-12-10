"""Calibrated head-height and legacy table-rest rules on mapped poses."""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import isfinite
from statistics import median
from typing import Any

import numpy as np

from target_selection import MappedPose


HEAD_HEIGHT_CONFIRMED = 'head_below_baseline_confirmed'
TOY_BOARD_CONFIRMED = 'head_near_toy_board_confirmed'


@dataclass(frozen=True)
class PostureConfig:
    baseline_seconds: float = 2.0
    baseline_min_samples: int = 10
    head_drop_ratio: float = 0.30
    forearm_distance_ratio: float = 0.35
    hold_seconds: float = 1.0
    confidence: float = 0.7
    max_gap_seconds: float = 0.25
    allow_head_fallback: bool = True
    head_height_only: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.allow_head_fallback, bool):
            raise ValueError('allow_head_fallback must be bool')
        if not isinstance(self.head_height_only, bool):
            raise ValueError('head_height_only must be bool')
        for name in ("baseline_seconds", "head_drop_ratio", "forearm_distance_ratio",
                     "hold_seconds", "max_gap_seconds"):
            value = getattr(self, name)
            if not isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if (not isinstance(self.baseline_min_samples, int)
                or isinstance(self.baseline_min_samples, bool)
                or self.baseline_min_samples < 1):
            raise ValueError("baseline_min_samples must be a positive integer")
        if not isfinite(self.confidence) or not 0 <= self.confidence <= 1:
            raise ValueError("confidence must be between zero and one")


@dataclass(frozen=True)
class PostureResult:
    state: str
    detail: str
    head_drop_ratio: float | None = None
    forearm_distance_ratio: float | None = None
    held_seconds: float = 0.0
    baseline_samples: int = 0
    baseline_head_y: float | None = None
    baseline_shoulder_width: float | None = None
    head_landmark_index: int | None = None
    head_reference_count: int = 0


class ToyBoardRestDetector:
    """Compare head height to the current or last observed basic board."""

    def __init__(self, *, tolerance, hold_seconds, max_gap_seconds):
        self.tolerance = tolerance
        self.hold_ms = hold_seconds * 1000
        self.max_gap_ms = max_gap_seconds * 1000
        self.box = None
        self.last_detection_ms = None
        self.reset_observations()

    @property
    def reference(self):
        if self.box is None:
            return None
        return {'box': list(self.box), 'top_y': self.box[1], 'class': 'basic',
                'last_detection_ms': self.last_detection_ms}

    def reset_observations(self):
        self._start_ms = self._previous_ms = self._key = None

    def _observe_board(self, timestamp_ms, basic_boxes):
        largest, largest_area = None, 0
        for candidate in basic_boxes:
            box = TableRestDetector._box(candidate)
            if box is None:
                continue
            area = (box[2] - box[0]) * (box[3] - box[1])
            if area > largest_area:
                largest, largest_area = box, area
        if largest is not None:
            self.box = tuple(float(value) for value in largest)
            self.last_detection_ms = timestamp_ms

    def update(self, timestamp_ms, basic_boxes, posture, *, identity_key, trusted):
        self._observe_board(timestamp_ms, basic_boxes)
        if (identity_key != self._key or
                self._previous_ms is not None and timestamp_ms - self._previous_ms > self.max_gap_ms):
            self._start_ms = None
        self._key, self._previous_ms = identity_key, timestamp_ms
        if posture is None or not trusted:
            self._start_ms = None
            return None if posture is None else replace(posture, state='unknown', detail='pose_unavailable',
                                                         held_seconds=0)
        if self.box is None:
            self._start_ms = None
            return replace(posture, state='unknown', detail='toy_board_not_detected', held_seconds=0)
        if posture.head_drop_ratio is None or posture.baseline_head_y is None or not posture.baseline_shoulder_width:
            self._start_ms = None
            return replace(posture, held_seconds=0)
        scale = posture.baseline_shoulder_width
        head_y = posture.baseline_head_y + posture.head_drop_ratio * scale
        if abs(head_y - self.box[1]) > self.tolerance * scale:
            self._start_ms = None
            return replace(posture, state='normal', detail='head_not_near_toy_board', held_seconds=0)
        if self._start_ms is None:
            self._start_ms = timestamp_ms
        elapsed = timestamp_ms - self._start_ms
        confirmed = elapsed >= self.hold_ms
        return replace(posture, state='resting' if confirmed else 'candidate',
                       detail=TOY_BOARD_CONFIRMED if confirmed else 'holding_head_near_toy_board',
                       held_seconds=elapsed / 1000)


class TableRestDetector:
    """Calibrate once per video, then require continuous source-time evidence.

    Videos contain one fixed-position subject. Selection changes clear event
    continuity via reset_observations, retaining completed calibration. A new
    video creates a new instance. Missing poses never supply event evidence.

    Upright calibration keeps the original fixed nose/face anchor, while
    learning each reliable head point's offset to that anchor. Afterward any
    calibrated reliable head point can recover the same reference position.
    No point is assigned a baseline from an occluded or resting observation.
    """

    def __init__(self, config: PostureConfig | None = None) -> None:
        self.config = config or PostureConfig()
        self.reset()

    def reset(self) -> None:
        self._last_timestamp_ms: int | None = None
        self._baseline_head_y: float | None = None
        self._baseline_shoulder_width: float | None = None
        self._positive_started_ms: int | None = None
        self._head_indices: tuple[int, ...] | None = None
        self._calibration_started_ms: int | None = None
        self._head_samples: list[float] = []
        self._width_samples: list[float] = []
        self._head_offset_samples: dict[int, list[np.ndarray]] = {}
        self._head_offsets: dict[int, np.ndarray] = {}
        self._active_head_index: int | None = None
        self._frame_head_index: int | None = None

    @property
    def baseline_ready(self) -> bool:
        return self._baseline_head_y is not None

    def reset_observations(self) -> None:
        """Break event continuity but keep the video's completed calibration."""
        self._last_timestamp_ms = None
        self._positive_started_ms = None
        self._active_head_index = None
        self._frame_head_index = None
        if not self.baseline_ready:
            self._clear_calibration()

    def _clear_calibration(self) -> None:
        self._calibration_started_ms = None
        self._head_samples.clear()
        self._width_samples.clear()
        self._head_indices = None
        self._head_offset_samples.clear()
        self._head_offsets.clear()
        self._active_head_index = None

    @property
    def calibration_reference(self):
        if not self.baseline_ready:
            return None
        return {'baseline_head_y': self._baseline_head_y,
                'baseline_shoulder_width': self._baseline_shoulder_width,
                'primary_head_indices': list(self._head_indices),
                'head_offsets': {str(index): value.tolist() for index, value in self._head_offsets.items()},
                'head_reference_samples': {str(index): len(self._head_offset_samples[index])
                                           for index in self._head_offsets},
                'allow_head_fallback': self.config.allow_head_fallback}

    def _result(self, state: str, detail: str,
                drop: float | None = None, distance: float | None = None,
                held: float = 0.0) -> PostureResult:
        return PostureResult(state, detail, drop, distance, held,
                             len(self._head_samples), self._baseline_head_y,
                             self._baseline_shoulder_width, self._frame_head_index,
                             len(self._head_offsets))

    def _unknown(self, detail: str) -> PostureResult:
        self._positive_started_ms = None
        if not self.baseline_ready:
            self._clear_calibration()
        return self._result("unknown", detail)

    def _point(self, pose: MappedPose, index: int) -> np.ndarray | None:
        try:
            point = np.asarray(pose.points[index], dtype=float)
            visibility = float(pose.visibility[index])
            presence = float(pose.presence[index])
        except (AttributeError, IndexError, TypeError, ValueError):
            return None
        if (point.shape != (2,) or not np.isfinite(point).all()
                or not isfinite(visibility) or not isfinite(presence)
                or visibility < self.config.confidence
                or presence < self.config.confidence):
            return None
        return point

    def _head(self, pose: MappedPose) -> np.ndarray | None:
        if self._head_indices is None:
            if self._point(pose, 0) is not None:
                self._head_indices = (0,)
            else:
                visible = tuple(i for i in range(1, 11)
                                if self._point(pose, i) is not None)
                if len(visible) < 3:
                    return None
                self._head_indices = visible
        points = [self._point(pose, i) for i in self._head_indices]
        if any(point is None for point in points):
            return None
        return np.median(np.asarray(points), axis=0)

    def _runtime_head(self, pose, box):
        """Prefer the last usable feature; all offsets are frozen at calibration."""
        order = ([self._active_head_index] if self._active_head_index is not None else []) + list(range(11))
        outside, uncalibrated = False, False
        for index in dict.fromkeys(order):
            point = self._point(pose, index)
            if point is None:
                continue
            if index not in self._head_offsets:
                uncalibrated = uncalibrated or self._inside(point, box)
                continue
            head = point - self._head_offsets[index]
            if self._inside(point, box) and self._inside(head, box):
                return (head, index, point), ''
            outside = True
        return None, ('head_outside_person' if outside else
                      'head_reference_unavailable' if uncalibrated else 'head_unavailable')

    def _forearms(self, pose, head, box):
        result = []
        for elbow_index, wrist_index in ((13, 15), (14, 16)):
            elbow, wrist = self._point(pose, elbow_index), self._point(pose, wrist_index)
            if (elbow is None or wrist is None
                    or not self._inside(elbow, box) or not self._inside(wrist, box)):
                continue
            distance = self._segment_distance(head, elbow, wrist)
            if distance is not None:
                result.append((distance, elbow, wrist))
        return result

    def evidence_signature(self, pose, bbox):
        """Peek at the calibrated head and any points required by the selected rule."""
        if not self.baseline_ready:
            return None, 'upright_baseline_required'
        box = self._box(bbox)
        if box is None:
            return None, 'invalid_person_box'
        selected, reason = self._runtime_head(pose, box)
        if selected is None:
            return None, reason
        head, _, raw = selected
        if self.config.head_height_only:
            return raw[None, :], ''
        forearms = self._forearms(pose, head, box)
        if not forearms:
            return None, 'forearm_unavailable'
        _, elbow, wrist = min(forearms, key=lambda item: item[0])
        return np.vstack([raw, elbow, wrist]), ''

    @staticmethod
    def _box(bbox: Any) -> np.ndarray | None:
        try:
            box = np.asarray(bbox, dtype=float).reshape(-1)
        except (TypeError, ValueError):
            return None
        if (box.size != 4 or not np.isfinite(box).all()
                or np.any(box[2:] <= box[:2])):
            return None
        return box

    @staticmethod
    def _inside(point: np.ndarray, box: np.ndarray | None) -> bool:
        if box is None:
            return True
        margin = (box[2:] - box[:2]) * 0.10
        return bool(np.all(point >= box[:2] - margin)
                    and np.all(point <= box[2:] + margin))

    @staticmethod
    def _segment_distance(head: np.ndarray, elbow: np.ndarray,
                          wrist: np.ndarray) -> float | None:
        segment = wrist - elbow
        length_squared = float(segment @ segment)
        if not isfinite(length_squared) or length_squared <= 1e-12:
            return None
        fraction = float(np.clip((head - elbow) @ segment / length_squared, 0, 1))
        distance = float(np.linalg.norm(head - (elbow + fraction * segment)))
        return distance if isfinite(distance) else None

    def update(self, pose: MappedPose | None, timestamp_ms: int,
               bbox: Any = None) -> PostureResult:
        if (not isinstance(timestamp_ms, (int, np.integer))
                or isinstance(timestamp_ms, bool) or timestamp_ms < 0):
            raise ValueError("timestamp_ms must be a nonnegative integer")
        if self._last_timestamp_ms is not None and timestamp_ms <= self._last_timestamp_ms:
            raise ValueError("posture timestamps must increase strictly")
        gap = (None if self._last_timestamp_ms is None
               else timestamp_ms - self._last_timestamp_ms)
        self._last_timestamp_ms = int(timestamp_ms)
        self._frame_head_index = None
        if gap is not None and gap > self.config.max_gap_seconds * 1000:
            self._positive_started_ms = None
            if not self.baseline_ready:
                self._clear_calibration()
        if pose is None:
            return self._unknown("pose_unavailable")
        box = None if bbox is None else self._box(bbox)
        if bbox is not None and box is None:
            return self._unknown("invalid_person_box")
        if self.baseline_ready and self.config.allow_head_fallback:
            selected, reason = self._runtime_head(pose, box)
            if selected is None:
                return self._unknown(reason)
            head, index, _ = selected
            self._active_head_index = self._frame_head_index = index
        else:
            head = self._head(pose)
            if head is not None and self._head_indices and len(self._head_indices) == 1:
                self._frame_head_index = self._head_indices[0]
        if head is None:
            return self._unknown("head_unavailable")
        if not self._inside(head, box):
            return self._unknown("head_outside_person")

        if not self.baseline_ready:
            shoulders = [self._point(pose, i) for i in (11, 12)]
            if any(point is None for point in shoulders):
                return self._unknown("baseline_shoulders_unavailable")
            if not all(self._inside(point, box) for point in shoulders):
                return self._unknown("baseline_shoulders_outside_person")
            shoulder_points = np.asarray(shoulders)
            width = float(np.linalg.norm(shoulder_points[0] - shoulder_points[1]))
            if not isfinite(width) or width <= 1e-6:
                return self._unknown("baseline_shoulder_width_invalid")
            # Calibration needs an upright reference, never a resting pose.
            if head[1] > float(np.mean(shoulder_points[:, 1])) - 0.15 * width:
                return self._unknown("upright_baseline_required")
            if self._calibration_started_ms is None:
                self._calibration_started_ms = int(timestamp_ms)
            self._head_samples.append(float(head[1]))
            self._width_samples.append(width)
            for index in range(11):
                point = self._point(pose, index)
                if point is not None and self._inside(point, box):
                    self._head_offset_samples.setdefault(index, []).append(point - head)
            elapsed = (timestamp_ms - self._calibration_started_ms) / 1000
            if (elapsed < self.config.baseline_seconds
                    or len(self._head_samples) < self.config.baseline_min_samples):
                return self._result("calibrating", "collecting_upright_baseline")
            self._baseline_head_y = float(median(self._head_samples))
            self._baseline_shoulder_width = float(median(self._width_samples))
            self._head_offsets = {index: np.median(samples, axis=0)
                                  for index, samples in self._head_offset_samples.items()
                                  if len(samples) >= self.config.baseline_min_samples}
            if self.config.allow_head_fallback:
                selected, reason = self._runtime_head(pose, box)
                if selected is None:
                    return self._unknown(reason)
                head, index, _ = selected
                self._active_head_index = self._frame_head_index = index

        drop = (float(head[1]) - self._baseline_head_y) / self._baseline_shoulder_width
        if not isfinite(drop):
            return self._unknown("head_geometry_invalid")
        if self.config.head_height_only:
            if drop <= 0:
                self._positive_started_ms = None
                return self._result('normal', 'head_at_or_above_baseline', drop)
            return self._hold(timestamp_ms, drop, None, 'holding_head_below_baseline', HEAD_HEIGHT_CONFIRMED)
        forearms = self._forearms(pose, head, box)
        if not forearms:
            return self._unknown("forearm_unavailable")
        distance_ratio = min(item[0] for item in forearms) / self._baseline_shoulder_width
        if drop < self.config.head_drop_ratio or distance_ratio > self.config.forearm_distance_ratio:
            self._positive_started_ms = None
            return self._result("normal", "posture_conditions_not_met", drop, distance_ratio)
        return self._hold(timestamp_ms, drop, distance_ratio, 'holding_posture', 'suspected_table_rest')

    def _hold(self, timestamp_ms, drop, distance_ratio, candidate_detail, confirmed_detail):
        if self._positive_started_ms is None:
            self._positive_started_ms = int(timestamp_ms)
        held = (timestamp_ms - self._positive_started_ms) / 1000
        if held >= self.config.hold_seconds:
            return self._result('resting', confirmed_detail, drop, distance_ratio, held)
        return self._result('candidate', candidate_detail, drop, distance_ratio, held)
