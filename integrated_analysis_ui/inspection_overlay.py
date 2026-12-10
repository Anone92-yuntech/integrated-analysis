"""Draw only reported observations, in the coordinate space of the analyzed frame."""
import cv2
import numpy as np
from PIL import Image


TARGET = (90, 205, 160)
PERSON = (189, 167, 141)
POSE = (142, 246, 148)
PARTIAL = (245, 191, 75)
HAND = (255, 177, 70)
FACE = (207, 154, 255)
TOY = (73, 178, 255)
HISTORY = (130, 135, 209)
SEAT = (224, 219, 110)


def recent_contact_boxes(analyzer, attention, timestamp):
    """Identify the latest contributing historical toy for hands without a current match."""
    from attention_engine import calculate_iou

    result = set()
    threshold = analyzer.iou_threshold
    for hand in attention.hand_boxes:
        if any(calculate_iou(hand, toy) > threshold for toy in attention.toy_boxes):
            continue
        for recorded, boxes in reversed(analyzer._history):
            if recorded >= timestamp:
                continue
            if timestamp - recorded >= analyzer.history_ms:
                break
            matches = [tuple(toy) for toy in boxes if calculate_iou(hand, toy) > threshold]
            if matches:
                result.update(matches)
                break
    return sorted(result)


def _draw_box(canvas, rectangle, scale, color, label=''):
    if rectangle is None:
        return
    values = np.asarray(rectangle, dtype=float)
    if values.shape != (4,) or not np.all(np.isfinite(values)):
        return
    height, width = canvas.shape[:2]
    corners = np.clip(values.reshape(2, 2) * scale, (0, 0), (width - 1, height - 1))
    start, end = np.rint(corners).astype(int)
    if np.any(end <= start):
        return
    cv2.rectangle(canvas, tuple(start), tuple(end), color, 2, cv2.LINE_AA)
    if label:
        origin = (int(start[0]), max(14, int(start[1]) - 4))
        cv2.putText(canvas, label, origin, cv2.FONT_HERSHEY_SIMPLEX, .48, (10, 20, 20), 3, cv2.LINE_AA)
        cv2.putText(canvas, label, origin, cv2.FONT_HERSHEY_SIMPLEX, .48, color, 1, cv2.LINE_AA)


def _draw_landmarks(canvas, points, scale, connections, color, valid=None, point_radius=2):
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or not len(points):
        return
    pixels = points * scale
    height, width = canvas.shape[:2]
    inside = (np.isfinite(pixels).all(axis=1) & (pixels >= 0).all(axis=1)
              & (pixels < (width, height)).all(axis=1))
    if valid is not None:
        inside &= valid
    positions = {index: tuple(np.minimum(np.rint(pixels[index]).astype(int), (width - 1, height - 1)))
                 for index in np.flatnonzero(inside)}
    for first, second in connections:
        if first in positions and second in positions:
            cv2.line(canvas, positions[first], positions[second], color, 1 if not point_radius else 2, cv2.LINE_AA)
    if point_radius:
        for position in positions.values():
            cv2.circle(canvas, position, point_radius, color, -1, cv2.LINE_AA)


def _draw_crop_landmarks(canvas, group, crop, scale, connections, color, point_radius):
    if group is None or crop is None:
        return
    normalized = np.asarray([(point.x, point.y) for point in group.landmark], dtype=float)
    if not len(normalized):
        return
    left, top, width, height = crop
    valid = (normalized >= 0).all(axis=1) & (normalized <= 1).all(axis=1)
    _draw_landmarks(canvas, normalized * (width, height) + (left, top), scale,
                    connections, color, valid, point_radius)


def render_preview(frame, attention, behavior, emotion, mode, confidence, *, history_boxes=()):
    """Produce a detached aspect-fit preview without changing any inference input."""
    if mode not in ('preview', 'overlay'):
        raise ValueError('A preview requires preview or overlay mode')
    height, width = frame.shape[:2]
    shrink = min(1, 1280 / width, 720 / height)
    size = max(1, round(width * shrink)), max(1, round(height * shrink))
    canvas = (cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
              if size != (width, height) else frame.copy())
    scale = np.asarray((size[0] / width, size[1] / height))
    tracking = attention.tracking
    observed = [track for track in tracking.tracks if track.observed]
    target = next((track for track in observed if track.track_id == tracking.target_id), None)
    trusted = target is not None and tracking.state != 'uncertain'
    if mode == 'preview':
        if trusted:
            _draw_box(canvas, target.bbox, scale, TARGET)
    else:
        import mediapipe as mp

        for track in observed:
            selected = track is target and trusted
            _draw_box(canvas, track.bbox, scale, TARGET if selected else PERSON,
                      f'{"Target" if selected else "ID"} {track.track_id}')
        _draw_box(canvas, behavior.seat.seat_roi, scale, SEAT, 'Seat')
        for box in attention.toy_boxes:
            _draw_box(canvas, box, scale, TOY, 'Toy')
        board_label = ('Basic Ref (last seen)' if getattr(attention, 'table_rest_board_historical', False)
                       else 'Basic Ref')
        _draw_box(canvas, getattr(attention, 'table_rest_board', None), scale, (220, 190, 90), board_label)
        if trusted and tracking.pose is not None:
            pose = tracking.pose
            reliable = (np.asarray(pose.visibility) >= confidence) & (np.asarray(pose.presence) >= confidence)
            reliable &= np.isfinite(pose.visibility) & np.isfinite(pose.presence)
            _draw_landmarks(canvas, pose.points, scale, mp.solutions.pose.POSE_CONNECTIONS, POSE, reliable)
        elif (trusted and getattr(tracking, 'posture_partial_pose', False)
              and getattr(tracking, 'posture_identity_trusted', False)
              and tracking.posture_points is not None):
            _draw_landmarks(canvas, tracking.posture_points, scale, ((1, 2),), PARTIAL, point_radius=4)
        if trusted and tracking.state == 'locked':
            for box in history_boxes:
                _draw_box(canvas, box, scale, HISTORY, 'Toy (recent)')
            for box in attention.hand_boxes:
                _draw_box(canvas, box, scale, HAND, 'Hand')
            _draw_box(canvas, emotion.face_bbox, scale, FACE, 'Face')
            landmarks = attention.holistic
            if landmarks is not None and attention.hand_boxes:
                for name in ('left_hand_landmarks', 'right_hand_landmarks'):
                    _draw_crop_landmarks(canvas, getattr(landmarks, name, None), attention.crop_rect, scale,
                        mp.solutions.hands.HAND_CONNECTIONS, HAND, 2)
            if landmarks is not None and emotion.face_bbox is not None:
                _draw_crop_landmarks(canvas, getattr(landmarks, 'face_landmarks', None), attention.crop_rect, scale,
                    mp.solutions.face_mesh.FACEMESH_CONTOURS, FACE, 0)
    return Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
