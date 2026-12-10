"""Holistic's hand/face subgraphs driven by the validated Tasks pose.

MediaPipe 0.10.21 ships this graph and its existing hand/face model assets. We
remove the PoseLandmarkCpu node, expose its normalized-landmark output as an
input, and retain the original hand recrop/tracking and refined face models.
No second body detector or body landmark model runs in this graph.
"""
from dataclasses import dataclass
from pathlib import Path

import mediapipe as mp
import numpy as np
from mediapipe.framework import calculator_pb2
from mediapipe.framework.formats import landmark_pb2
from mediapipe.python.solution_base import SolutionBase


def build_graph_config():
    source = Path(mp.__file__).parent / 'modules/holistic_landmark/holistic_landmark_cpu.binarypb'
    config = calculator_pb2.CalculatorGraphConfig.FromString(source.read_bytes())
    pose_nodes = [node for node in config.node if node.calculator == 'PoseLandmarkCpu']
    if len(pose_nodes) != 1:
        raise RuntimeError('Unsupported MediaPipe Holistic graph; expected exactly one PoseLandmarkCpu')
    kept = [node for node in config.node if node.calculator != 'PoseLandmarkCpu']
    del config.node[:]
    config.node.extend(kept)
    del config.input_stream[:]
    config.input_stream.extend(['IMAGE:image', 'POSE_LANDMARKS:pose_landmarks'])
    del config.input_side_packet[:]
    config.input_side_packet.append('REFINE_FACE_LANDMARKS:refine_face_landmarks')
    del config.output_stream[:]
    config.output_stream.extend(['LEFT_HAND_LANDMARKS:left_hand_landmarks',
                                 'RIGHT_HAND_LANDMARKS:right_hand_landmarks',
                                 'FACE_LANDMARKS:face_landmarks'])
    config.ClearField('type')
    return config


def pose_proto(landmarks):
    """Copy actual current normalized Tasks landmarks, including depth/quality."""
    if landmarks is None or len(landmarks) != 33:
        raise ValueError('Shared hand/face graph needs 33 current Tasks pose landmarks')
    result = landmark_pb2.NormalizedLandmarkList()
    for point in landmarks:
        try:
            values = np.asarray([point.x, point.y, point.z, point.visibility, point.presence], dtype=float)
        except (AttributeError, TypeError, ValueError) as exc:
            raise ValueError('Shared pose landmarks must include x/y/z and current confidence') from exc
        if not np.isfinite(values).all() or not (0 <= values[3] <= 1 and 0 <= values[4] <= 1):
            raise ValueError('Invalid shared pose landmark coordinates or confidence')
        result.landmark.add(x=float(values[0]), y=float(values[1]), z=float(values[2]),
                            visibility=float(values[3]), presence=float(values[4]))
    return result


@dataclass
class HandFaceResult:
    pose_landmarks: object
    left_hand_landmarks: object | None
    right_hand_landmarks: object | None
    face_landmarks: object | None


class SharedPoseHandFace:
    def __init__(self, *, refine_face_landmarks=True):
        self._solution = SolutionBase(
            graph_config=build_graph_config(),
            side_inputs={'refine_face_landmarks': refine_face_landmarks},
            outputs=['left_hand_landmarks', 'right_hand_landmarks', 'face_landmarks'])
        self._closed = False

    def process(self, rgb, landmarks):
        if self._closed:
            raise RuntimeError('Shared pose hand/face graph is closed')
        pose = pose_proto(landmarks)
        result = self._solution.process({'image': rgb, 'pose_landmarks': pose})
        return HandFaceResult(pose, result.left_hand_landmarks,
                              result.right_hand_landmarks, result.face_landmarks)

    def close(self):
        if not self._closed:
            self._closed = True
            self._solution.close()
