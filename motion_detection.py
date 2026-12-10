"""Source-time motion rules for the selected person's head and wrists.

These rules describe visible movement, not emotions or age.  Geometry is in
analysis-frame pixels.  Wrist positions are relative to the shoulder midpoint
and divided by a fixed reference shoulder width.  Head turning is a 2-D proxy:
the nose's signed projection along the current eye/ear axis divided by its
fixed initial distance, relative to a short initial neutral reference. A rigid
translation of the head is not a turn. Completed scales and neutral reference
survive observation/selection resets within a single-subject video.

``shake_min_turns=4`` means four alternating arrivals at left/right extremes
inside two seconds (L,R,L,R or R,L,R,L).  The first extreme counts as one.
Missing observations never interpolate across the gap or contribute events.
Horizontal wrist strokes use actual source observations in the last two
seconds. A reversal must cover the minimum stroke span before it confirms a
new direction, so smaller tracking wiggles do not split a stroke. The latest
observed leg may count once its measured span reaches the minimum. Plateaus
use the first arrival as the previous stroke's end and the last equal extreme
as the following stroke's start, excluding the stationary pause between them.
All thresholds are initial experimental settings requiring video validation.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np


@dataclass(frozen=True)
class MotionConfig:
    window_seconds: float = 2.0
    shake_min_turns: int = 4
    shake_threshold: float = 0.15
    shake_min_interval: float = 0.15
    # Retained constructor/metadata fields for old callers. Frequency, cycle,
    # total-duration, upper-amplitude and sample-count gates are inactive.
    wave_min_hz: float = 2.0
    wave_min_amplitude: float = 0.05
    wave_max_amplitude: float = 0.25
    wave_min_cycles: int = 3
    wave_min_seconds: float = 1.5
    confidence: float = 0.7
    max_gap_seconds: float = 0.2
    head_calibration_seconds: float = 0.5
    wave_min_samples: int = 12
    wave_relative_span_ratio: float = 0.8
    wave_max_segment_seconds: float = 0.25
    wave_horizontal_vertical_ratio: float = 1.5
    wave_required_other_segments: int = 2

    def __post_init__(self) -> None:
        positive = (
            "window_seconds", "shake_threshold", "shake_min_interval",
            "wave_min_hz", "wave_min_amplitude", "wave_max_amplitude",
            "wave_min_seconds", "max_gap_seconds", "head_calibration_seconds",
            "wave_max_segment_seconds", "wave_horizontal_vertical_ratio",
        )
        for name in positive:
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not math.isfinite(self.confidence) or not 0 <= self.confidence <= 1:
            raise ValueError("confidence must be between zero and one")
        if self.shake_min_turns < 2 or self.wave_min_cycles < 1 or self.wave_min_samples < 1:
            raise ValueError("turns, cycles, and sample counts are too small")
        if (isinstance(self.wave_relative_span_ratio, bool)
                or not math.isfinite(self.wave_relative_span_ratio)
                or not 0 < self.wave_relative_span_ratio <= 1):
            raise ValueError("wave_relative_span_ratio must lie in (0,1]")
        if (isinstance(self.wave_required_other_segments, bool)
                or not isinstance(self.wave_required_other_segments, int)
                or self.wave_required_other_segments < 1):
            raise ValueError("wave_required_other_segments must be a positive integer")


@dataclass
class MotionResult:
    head_state: str = "unknown"
    left_state: str = "unknown"
    right_state: str = "unknown"
    head_detail: str = "head_unavailable"
    left_detail: str = "wrist_unavailable"
    right_detail: str = "wrist_unavailable"
    turn_count: int = 0
    metrics: dict[str, Any] = field(default_factory=dict)

    @property
    def head_shake(self) -> bool:
        return self.head_state == "active"

    @property
    def left_wave(self) -> bool:
        return self.left_state == "active"

    @property
    def right_wave(self) -> bool:
        return self.right_state == "active"

    @property
    def wave_state(self) -> str:
        if self.left_wave and self.right_wave:
            return "both"
        if self.left_wave:
            return "left"
        if self.right_wave:
            return "right"
        if self.left_state == "unknown" or self.right_state == "unknown":
            return "unknown"
        if self.left_state == "calibrating" or self.right_state == "calibrating":
            return "calibrating"
        return "none"


class MotionDetector:
    def __init__(self, config: MotionConfig | None = None) -> None:
        self.config = config or MotionConfig()
        self.reset()

    def reset(self, *, preserve_reference: bool = False) -> None:
        """Clear event evidence; retain completed references within one video."""
        self._last_timestamp: int | None = None
        if not preserve_reference:
            self._scale: float | None = None
        self._reset_head(preserve_reference=preserve_reference)
        self._hands: dict[str, deque] = {"left": deque(), "right": deque()}

    @property
    def scale(self) -> float | None:
        return self._scale

    def _reset_head(self, *, preserve_reference: bool = True) -> None:
        if not preserve_reference or getattr(self, '_neutral', None) is None:
            self._face_pair: tuple[int, int] | None = None
            self._face_width: float | None = None
            self._neutral: float | None = None
        self._head_calibration: list[tuple[float, float]] = []
        self._head_last: tuple[float, float] | None = None
        self._head_side = 0
        self._turns: deque[tuple[float, int]] = deque()

    def _point(self, pose: Any, index: int, bbox: Any) -> np.ndarray | None:
        if pose is None:
            return None
        try:
            p = np.asarray(pose.points[index], dtype=float)
            visibility = float(pose.visibility[index])
            presence = float(pose.presence[index])
            if p.shape != (2,) or not np.isfinite(p).all():
                return None
            if not math.isfinite(visibility) or not math.isfinite(presence):
                return None
            if min(visibility, presence) < self.config.confidence:
                return None
            if bbox is not None:
                box = np.asarray(bbox, dtype=float).reshape(-1)[:4]
                if box.size != 4 or not np.isfinite(box).all() or np.any(box[2:] <= box[:2]):
                    return None
                margin = (box[2:] - box[:2]) * 0.25
                if np.any(p < box[:2] - margin) or np.any(p > box[2:] + margin):
                    return None
            return p
        except (AttributeError, IndexError, TypeError, ValueError):
            return None

    def update(self, pose: Any, timestamp_ms: int, scale: float | None = None,
               bbox: Any = None) -> MotionResult:
        timestamp = float(timestamp_ms)
        if not math.isfinite(timestamp) or (self._last_timestamp is not None and timestamp <= self._last_timestamp):
            raise ValueError("motion timestamps must be finite and strictly increasing")
        t = timestamp / 1000.0
        if self._last_timestamp is not None and (timestamp - self._last_timestamp) / 1000 > self.config.max_gap_seconds + 1e-9:
            self._reset_head()
            for history in self._hands.values():
                history.clear()
        self._last_timestamp = timestamp
        shoulders = [self._point(pose, i, bbox) for i in (11, 12)]
        shoulder_center = None
        if all(p is not None for p in shoulders):
            width = float(np.linalg.norm(shoulders[0] - shoulders[1]))
            if width > 1:
                shoulder_center = (shoulders[0] + shoulders[1]) / 2
        try:
            supplied_scale = float(scale) if scale is not None else float("nan")
        except (TypeError, ValueError):
            supplied_scale = float("nan")
        if self._scale is None:
            if math.isfinite(supplied_scale) and supplied_scale > 1:
                self._scale = supplied_scale
            elif shoulder_center is not None:
                self._scale = width
        result = MotionResult(metrics={"reference_shoulder_width_px": self._scale})
        result.head_state, result.head_detail, result.turn_count, head_metrics = self._head(pose, t, bbox)
        result.metrics.update(head_metrics)
        for name, index in (("left", 15), ("right", 16)):
            wrist = self._point(pose, index, bbox)
            point = None
            if wrist is not None and shoulder_center is not None and self._scale is not None:
                point = (wrist - shoulder_center) / self._scale
            state, detail, metrics = self._hand(name, point, t)
            setattr(result, f"{name}_state", state)
            setattr(result, f"{name}_detail", detail)
            result.metrics.update({f"{name}_{key}": value for key, value in metrics.items()})
        return result

    def _head(self, pose: Any, t: float, bbox: Any) -> tuple[str, str, int, dict]:
        nose = self._point(pose, 0, bbox)
        if self._face_pair is None:
            # Prefer the wider ear pair, then fall back to the eye centers.  Do
            # not switch pairs while a valid history is accumulating.
            for pair in ((7, 8), (2, 5)):
                if all(self._point(pose, i, bbox) is not None for i in pair):
                    self._face_pair = pair
                    break
        pair_points = [self._point(pose, i, bbox) for i in self._face_pair] if self._face_pair else []
        if nose is None or len(pair_points) != 2 or any(p is None for p in pair_points):
            self._reset_head()
            return "unknown", "head_unavailable", 0, {}
        axis = pair_points[1] - pair_points[0]
        width = float(np.linalg.norm(axis))
        if width < 2 or (self._scale and not 0.04 * self._scale <= width <= 1.3 * self._scale):
            self._reset_head()
            return "unknown", "head_geometry_invalid", 0, {}
        if self._face_width is None:
            self._face_width = width
        # Only the current axis direction/center move. The distance used as
        # the threshold scale is measured once, never shortened by turning.
        ratio = float(np.dot(nose - (pair_points[0] + pair_points[1]) / 2, axis)
                      / (width * self._face_width))
        if abs(ratio) > 1.5:
            self._reset_head()
            return "unknown", "head_geometry_invalid", 0, {}
        if self._head_last is not None:
            dt, distance = t - self._head_last[0], abs(ratio - self._head_last[1])
            if dt > 0 and distance > 0.35 and distance / dt > 8:
                self._reset_head()
                return "unknown", "head_position_jump", 0, {}
        self._head_last = (t, ratio)
        metrics = {"head_turn_ratio": ratio,
                   "reference_face_width_px": self._face_width,
                   "face_pair": "ears" if self._face_pair == (7, 8) else "eyes"}
        if self._neutral is None:
            self._head_calibration.append((t, ratio))
            if t - self._head_calibration[0][0] + 1e-9 < self.config.head_calibration_seconds:
                return "calibrating", "head_neutral_calibration", 0, metrics
            values = [v for _, v in self._head_calibration]
            # A moving initial head does not establish a reliable neutral.
            if np.ptp(values) > self.config.shake_threshold:
                self._head_calibration = [(t, ratio)]
                return "calibrating", "head_neutral_not_stable", 0, metrics
            self._neutral = float(np.median(values))
            self._head_calibration.clear()
        delta = ratio - self._neutral
        metrics["head_turn_from_neutral"] = delta
        side = 1 if delta >= self.config.shake_threshold else -1 if delta <= -self.config.shake_threshold else 0
        while self._turns and t - self._turns[0][0] > self.config.window_seconds + 1e-9:
            self._turns.popleft()
        if not self._turns and side == 0:
            # After an old episode has expired and the head returns to neutral,
            # a new sequence may start on either side.  Holding one extreme
            # does not manufacture a new turn when the time window advances.
            self._head_side = 0
        if side and side != self._head_side:
            if not self._turns or t - self._turns[-1][0] + 1e-9 >= self.config.shake_min_interval:
                self._turns.append((t, side))
                self._head_side = side
        count = len(self._turns)
        state = "active" if count >= self.config.shake_min_turns else "normal"
        return state, "alternating_head_turns" if state == "active" else "insufficient_head_turns", count, metrics

    def _hand(self, name: str, point: np.ndarray | None, t: float) -> tuple[str, str, dict]:
        history = self._hands[name]
        if point is None:
            history.clear()
            return "unknown", "wrist_or_shoulders_unavailable", {}
        if history:
            dt = t - history[-1][0]
            if dt > self.config.max_gap_seconds + 1e-9:
                history.clear()
                return "unknown", "wrist_observation_gap", {}
        history.append((t, point.copy()))
        while history and t - history[0][0] > self.config.window_seconds + 1e-9:
            history.popleft()
        duration = t - history[0][0]
        metrics = {"valid_seconds": duration, "valid_samples": len(history)}
        if len(history) < 2:
            return "calibrating", "collecting_wrist_motion", metrics
        times = np.asarray([entry[0] for entry in history])
        points = np.asarray([entry[1] for entry in history])
        horizontal = float(np.ptp(points[:, 0]))
        vertical = float(np.ptp(points[:, 1]))
        segments = self._horizontal_segments(times, points[:, 0])
        largest = max((segment["span"] for segment in segments), default=0.0)
        required_span = max(largest * self.config.wave_relative_span_ratio,
                            self.config.wave_min_amplitude)
        # Find the actual maximum before applying the speed gate. A slower,
        # larger stroke cannot be discarded to make smaller fast strokes pass.
        maximum_index = next((i for i, segment in enumerate(segments)
                              if abs(segment["span"] - largest) <= 1e-9
                              and segment["duration_seconds"]
                              < self.config.wave_max_segment_seconds - 1e-9), None)
        qualified_other_count = 0
        for i, segment in enumerate(segments):
            segment["is_maximum"] = i == maximum_index
            segment["span_qualified"] = segment["span"] + 1e-9 >= required_span
            segment["duration_qualified"] = (segment["duration_seconds"]
                                              < self.config.wave_max_segment_seconds - 1e-9)
            segment["qualified_other"] = bool(i != maximum_index
                                               and segment["span_qualified"]
                                               and segment["duration_qualified"])
            qualified_other_count += int(segment["qualified_other"])
        horizontal_dominant = horizontal + 1e-9 >= self.config.wave_horizontal_vertical_ratio * vertical
        metrics.update(amplitude=horizontal, horizontal_span=horizontal,
                       vertical_span=vertical, maximum_segment_span=largest,
                       required_segment_span=required_span,
                       maximum_segment_index=maximum_index,
                       qualified_other_segments=qualified_other_count,
                       horizontal_dominant=horizontal_dominant, segments=segments)
        if not segments:
            return "normal", "insufficient_horizontal_span", metrics
        if not horizontal_dominant:
            return "normal", "motion_not_horizontal", metrics
        if maximum_index is None:
            return "normal", "maximum_horizontal_segment_too_slow", metrics
        if qualified_other_count < self.config.wave_required_other_segments:
            return "normal", "insufficient_matching_horizontal_segments", metrics
        return "active", "repeated_fast_horizontal_strokes", metrics

    def _horizontal_segments(self, times: np.ndarray, x: np.ndarray) -> list[dict]:
        """Measured alternating strokes with minimum-span reversal hysteresis.

        All endpoints are source observations. Flat extrema use the first
        arrival to end one leg, then the last equal observation to start the
        next. No smoothing, resampling, or synthetic endpoint is introduced.
        The ongoing terminal leg is included if it already spans the minimum.
        """
        if len(x) < 2:
            return []
        minimum = self.config.wave_min_amplitude
        epsilon = 1e-9
        segments: list[dict] = []
        direction = 0
        low = high = 0
        start = tip = tip_last = 0

        def append_segment(finished: bool) -> None:
            span = abs(float(x[tip] - x[start]))
            if span + epsilon >= minimum:
                segments.append({
                    "start_seconds": float(times[start]),
                    "end_seconds": float(times[tip]),
                    "start_x": float(x[start]), "end_x": float(x[tip]),
                    "span": span,
                    "duration_seconds": float(times[tip] - times[start]),
                    "direction": "right" if direction > 0 else "left",
                    "completed": finished,
                })

        for i in range(1, len(x)):
            if direction == 0:
                if x[i] <= x[low] + epsilon:
                    low = i
                if x[i] >= x[high] - epsilon:
                    high = i
                if x[i] - x[low] + epsilon >= minimum:
                    direction, start, tip, tip_last = 1, low, i, i
                elif x[high] - x[i] + epsilon >= minimum:
                    direction, start, tip, tip_last = -1, high, i, i
                continue
            if direction * (x[i] - x[tip]) > epsilon:
                tip = tip_last = i
            elif abs(float(x[i] - x[tip])) <= epsilon:
                tip_last = i
            elif direction * (x[tip] - x[i]) + epsilon >= minimum:
                append_segment(True)
                start, tip, tip_last = tip_last, i, i
                direction = -direction
        if direction:
            append_segment(False)
        return segments
