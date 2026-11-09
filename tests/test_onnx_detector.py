"""ONNX Runtime provider/fallback contracts without importing ORT or using GPU.

Session construction and inference are simulated. The public PersonDetector
still executes its real preprocessing, raw-head decode, filtering and NMS.
"""
from pathlib import Path
import json
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import person_detector as detector_module  # noqa: E402


CUDA = "CUDAExecutionProvider"
CPU = "CPUExecutionProvider"


def raw_head():
    """One person, its lower-score duplicate, and excluded raw predictions."""
    output = np.zeros((1, 3549, 85), dtype=np.float32)
    # stride 8, grid (2,3): model-pixel center 320,180, size 128,80.
    index = 3 * 52 + 2
    row = np.zeros(85, dtype=np.float32)
    row[:4] = [38, 19.5, np.log(16), np.log(10)]
    row[4:6] = [.9, .8]
    output[0, index] = row
    output[0, index + 1] = row
    output[0, index + 1, 0] -= 1
    output[0, index + 1, 4] = .8
    output[0, index + 2] = row
    output[0, index + 2, 0] -= 2
    output[0, index + 2, 6] = .99  # Bicycle wins, even with a high person score.
    output[0, index + 3] = row
    output[0, index + 3, 4] = .1  # Below the objectness * person cutoff.
    output[0, 10] = row
    output[0, 10, 2] = 1000  # Overflow geometry must be rejected.
    output[0, 11] = row
    output[0, 11, 4] = np.nan
    return output


class FakeCVNet:
    def __init__(self, output):
        self.output = output
        self.blob = None
        self.setPreferableBackend = Mock()
        self.setPreferableTarget = Mock()

    def setInput(self, blob):
        self.blob = blob.copy()

    def forward(self):
        return self.output.copy()


class FakeSession:
    def __init__(self, runtime, requested_providers, options):
        self.runtime = runtime
        self.requested_providers = requested_providers
        self.options = options
        self.is_cuda = CUDA in requested_providers
        self.providers = (list(runtime.actual_cuda_providers) if self.is_cuda else [CPU])
        self.fallback_disabled = False
        self.runs = []

    def get_providers(self):
        return list(self.providers)

    def get_provider_options(self):
        return {provider: ({"device_id": "0", "use_tf32": "0"} if provider == CUDA else {})
                for provider in self.providers}

    def disable_fallback(self):
        self.fallback_disabled = True

    def get_inputs(self):
        return self.runtime.inputs

    def get_outputs(self):
        return self.runtime.outputs

    def run(self, names, inputs):
        if not self.fallback_disabled:
            raise AssertionError("Python provider fallback must be disabled before warmup")
        self.runs.append((list(names), {key: value.copy() for key, value in inputs.items()}))
        if self.is_cuda and self.runtime.cuda_warmup_error and len(self.runs) == 1:
            raise RuntimeError(self.runtime.cuda_warmup_error)
        if self.is_cuda and self.runtime.cuda_runtime_error:
            raise RuntimeError(self.runtime.cuda_runtime_error)
        return [self.runtime.output.copy()]


class FakeORT:
    __version__ = "test-ort-1.21"

    def __init__(self):
        self.available_providers = [CUDA, CPU]
        self.actual_cuda_providers = [CUDA, CPU]
        self.cuda_initialization_error = None
        self.cpu_initialization_error = None
        self.cuda_warmup_error = None
        self.cuda_runtime_error = None
        self.inputs = [NS(name="input_tensor", type="tensor(float)", shape=[1, 3, 416, 416])]
        self.outputs = [NS(name="raw_head", type="tensor(float)", shape=[1, 3549, 85])]
        self.output = raw_head()
        self.session_attempts = []
        self.sessions = []
        self.preload_dlls = Mock()

    def get_available_providers(self):
        return list(self.available_providers)

    def SessionOptions(self):
        return NS()

    def InferenceSession(self, model_path, sess_options=None, providers=None):
        names = [item[0] if isinstance(item, tuple) else item for item in providers]
        self.session_attempts.append((model_path, names, sess_options))
        if CUDA in names and self.cuda_initialization_error:
            raise RuntimeError(self.cuda_initialization_error)
        if CUDA not in names and self.cpu_initialization_error is not None:
            raise self.cpu_initialization_error
        session = FakeSession(self, names, sess_options)
        self.sessions.append(session)
        return session


class OnnxRuntimeDetectorTests(unittest.TestCase):
    def setUp(self):
        self.runtime = FakeORT()
        self.cv_net = FakeCVNet(self.runtime.output)
        model = detector_module.DEFAULT_DETECTOR_MODEL
        original_import = detector_module.importlib.import_module

        def import_without_gpu(name, *args, **kwargs):
            return NS() if name == "torch" else original_import(name, *args, **kwargs)

        patches = [
            patch.object(detector_module, "_load_onnxruntime", return_value=self.runtime),
            patch.object(detector_module, "ensure_detector_model", return_value=model),
            patch.object(detector_module, "_sha256", return_value=detector_module.DETECTOR_MODEL_SHA256),
            patch.object(detector_module.cv2.dnn, "readNetFromONNX", return_value=self.cv_net),
            patch.object(detector_module.importlib, "import_module", side_effect=import_without_gpu),
        ]
        self.loader, self.model_loader, self.hasher, self.cv_loader, self.importer = [p.start() for p in patches]
        for item in reversed(patches):
            self.addCleanup(item.stop)

    def detector(self, backend="onnxruntime", device="cuda", **kwargs):
        return detector_module.PersonDetector(backend=backend, device=device, **kwargs)

    def test_original_opencv_cpu_path_never_imports_onnxruntime(self):
        detector = self.detector(backend="opencv", device="cpu")
        self.assertEqual(detector.backend, "opencv")
        self.assertEqual(detector.device, "cpu")
        self.assertEqual(detector.provenance["runtime"], "OpenCV DNN")
        self.assertIsNone(detector.provenance["onnxruntime_version"])
        self.loader.assert_not_called()
        self.cv_loader.assert_called_once()

    def test_auto_backend_with_explicit_cpu_uses_only_opencv(self):
        detector = self.detector(backend="auto", device="cpu")
        self.assertEqual(detector.backend, "opencv")
        self.assertEqual(detector.device, "cpu")
        self.assertEqual(detector.provenance["requested_backend"], "auto")
        self.assertEqual(detector.provenance["requested_device"], "cpu")
        self.assertFalse(detector.provenance["fallback_reason"])
        self.loader.assert_not_called()

    def test_auto_device_selects_cuda_session_with_one_float32_zero_warmup(self):
        detector = self.detector(backend="auto", device="auto")
        self.assertEqual(detector.backend, "onnxruntime")
        self.assertEqual(detector.device, "cuda")
        self.cv_loader.assert_not_called()
        self.runtime.preload_dlls.assert_called_once()
        session = self.runtime.sessions[0]
        self.assertTrue(session.fallback_disabled)
        self.assertEqual(len(session.runs), 1)
        names, feeds = session.runs[0]
        self.assertEqual(names, ["raw_head"])
        self.assertEqual(list(feeds), ["input_tensor"])
        blob = feeds["input_tensor"]
        self.assertEqual(blob.shape, (1, 3, 416, 416))
        self.assertEqual(blob.dtype, np.float32)
        self.assertFalse(blob.any())
        self.assertEqual(session.requested_providers[0], CUDA)

    def test_explicit_ort_cpu_does_not_attempt_cuda_or_preload_dlls(self):
        detector = self.detector(device="cpu")
        self.assertEqual(detector.backend, "onnxruntime")
        self.assertEqual(detector.device, "cpu")
        self.assertEqual(self.runtime.sessions[0].requested_providers, [CPU])
        self.assertEqual(detector.provenance["providers"], [CPU])
        self.runtime.preload_dlls.assert_not_called()
        self.cv_loader.assert_not_called()

    def test_unavailable_ort_warns_and_auto_backend_falls_back_to_opencv_cpu(self):
        self.loader.side_effect = RuntimeError("ONNX Runtime not installed")
        with self.assertWarns(Warning):
            detector = self.detector(backend="auto", device="auto")
        self.assertEqual((detector.backend, detector.device), ("opencv", "cpu"))
        self.assertIn("not installed", detector.provenance["fallback_reason"])
        self.cv_loader.assert_called_once()

    def test_cuda_dll_initialization_failure_warns_and_records_reason(self):
        self.runtime.cuda_initialization_error = "CUDA DLL could not load"
        with self.assertWarns(Warning):
            detector = self.detector(backend="auto", device="auto")
        self.assertEqual((detector.backend, detector.device), ("opencv", "cpu"))
        self.assertIn("CUDA DLL", detector.provenance["fallback_reason"])

    def test_declared_cuda_provider_but_actual_cpu_session_is_rejected(self):
        self.runtime.actual_cuda_providers = [CPU]
        for backend in ("auto", "onnxruntime"):
            with self.subTest(backend=backend), self.assertRaises(RuntimeError):
                self.detector(backend=backend, device="cuda")
        self.cv_loader.assert_not_called()
        self.assertTrue(all(session.get_providers() == [CPU] for session in self.runtime.sessions))

    def test_actual_cpu_session_in_auto_mode_warns_and_uses_opencv(self):
        self.runtime.actual_cuda_providers = [CPU]
        with self.assertWarns(Warning):
            detector = self.detector(backend="auto", device="auto")
        self.assertEqual((detector.backend, detector.device), ("opencv", "cpu"))
        self.assertTrue(detector.provenance["fallback_reason"])
        self.assertNotIn(CUDA, detector.provenance["providers"])

    def test_explicit_cuda_never_falls_back_when_provider_is_missing(self):
        self.runtime.available_providers = [CPU]
        for backend in ("auto", "onnxruntime"):
            with self.subTest(backend=backend), self.assertRaises(RuntimeError):
                self.detector(backend=backend, device="cuda")
        self.cv_loader.assert_not_called()
        self.assertEqual(self.runtime.session_attempts, [])

    def test_auto_warmup_failure_falls_back_before_reporting_gpu_ready(self):
        self.runtime.cuda_warmup_error = "CUDA execution warmup failed"
        with self.assertWarns(Warning):
            detector = self.detector(backend="auto", device="auto")
        self.assertEqual((detector.backend, detector.device), ("opencv", "cpu"))
        self.assertIn("warmup failed", detector.provenance["fallback_reason"])
        self.assertEqual(len(self.runtime.sessions), 1)
        self.cv_loader.assert_called_once()

    def test_explicit_cuda_warmup_failure_does_not_start_cpu(self):
        self.runtime.cuda_warmup_error = "warmup failed"
        with self.assertRaises(RuntimeError):
            self.detector(device="cuda")
        self.assertEqual(len(self.runtime.sessions), 1)
        self.cv_loader.assert_not_called()

    def test_ort_auto_falls_back_to_ort_cpu_instead_of_changing_runtime(self):
        self.runtime.cuda_warmup_error = "CUDA warmup failed"
        with self.assertWarns(Warning):
            detector = self.detector(backend="onnxruntime", device="auto")
        self.assertEqual((detector.backend, detector.device), ("onnxruntime", "cpu"))
        self.assertEqual(detector.provenance["providers"], [CPU])
        self.assertEqual([s.requested_providers[0] for s in self.runtime.sessions], [CUDA, CPU])
        self.assertIn("warmup failed", detector.provenance["fallback_reason"])
        self.cv_loader.assert_not_called()

    def test_ort_auto_without_cuda_provider_can_use_ort_cpu(self):
        self.runtime.available_providers = [CPU]
        with self.assertWarns(Warning):
            detector = self.detector(device="auto")
        self.assertEqual((detector.backend, detector.device), ("onnxruntime", "cpu"))
        self.assertEqual(len(self.runtime.sessions), 1)
        self.assertEqual(self.runtime.sessions[0].requested_providers, [CPU])
        self.cv_loader.assert_not_called()

    def test_ort_cpu_fallback_nonruntime_failure_retains_both_initialization_causes(self):
        self.runtime.cuda_initialization_error = "GPU initialization failed"
        self.runtime.cpu_initialization_error = ValueError("CPU metadata parsing failed")
        with self.assertWarns(Warning):
            with self.assertRaises(RuntimeError) as raised:
                self.detector(backend="onnxruntime", device="auto")
        self.assertIn("GPU initialization failed", str(raised.exception))
        self.assertIn("CPU metadata parsing failed", str(raised.exception))
        self.assertEqual([attempt[1][0] for attempt in self.runtime.session_attempts], [CUDA, CPU])
        self.cv_loader.assert_not_called()

    def test_metadata_rejects_incompatible_input_or_raw_output(self):
        cases = (
            ("inputs", [NS(name="input", type="tensor(float16)", shape=[1, 3, 416, 416])]),
            ("inputs", [NS(name="input", type="tensor(float)", shape=[1, 3, 640, 640])]),
            ("inputs", []),
            ("outputs", [NS(name="out", type="tensor(float)", shape=[1, 3549, 6])]),
            ("outputs", [NS(name="a", type="tensor(float)", shape=[1, 3549, 85]),
                         NS(name="b", type="tensor(float)", shape=[1, 3549, 85])]),
        )
        for name, metadata in cases:
            with self.subTest(name=name, metadata=metadata):
                runtime = FakeORT()
                setattr(runtime, name, metadata)
                self.loader.return_value = runtime
                with self.assertRaises(RuntimeError):
                    detector_module._ONNXRuntimeNet(detector_module.DEFAULT_DETECTOR_MODEL, 416, "cpu")
                self.assertEqual(runtime.sessions[0].runs, [])

    def test_warmup_validates_actual_shape_and_float32_dtype(self):
        for output in (np.zeros((1, 3549, 85), np.float64),
                       np.zeros((1, 3549, 6), np.float32)):
            with self.subTest(shape=output.shape, dtype=output.dtype):
                self.runtime.output = output
                with self.assertRaises(RuntimeError):
                    detector_module._ONNXRuntimeNet(detector_module.DEFAULT_DETECTOR_MODEL, 416, "cpu")

    def test_both_runtimes_share_exact_preprocessing_decode_filter_and_nms(self):
        cpu = self.detector(backend="opencv", device="cpu")
        gpu = self.detector(backend="onnxruntime", device="cuda")
        source = np.full((720, 1280, 3), [10, 20, 30], dtype=np.uint8)
        before = source.copy()
        cv_boxes, ort_boxes = cpu.detect(source), gpu.detect(source)
        np.testing.assert_array_equal(cv_boxes, ort_boxes)
        self.assertEqual(ort_boxes.shape, (1, 5))
        self.assertEqual(ort_boxes.dtype, np.float64)
        np.testing.assert_allclose(ort_boxes[0, :4], np.array([256, 140, 384, 220]) / (416 / 1280), atol=.001)
        self.assertAlmostEqual(ort_boxes[0, 4], .72, places=5)
        blob = self.runtime.sessions[0].runs[-1][1]["input_tensor"]
        np.testing.assert_array_equal(blob, self.cv_net.blob)
        self.assertEqual(blob.dtype, np.float32)
        self.assertTrue(blob.flags.c_contiguous)
        np.testing.assert_array_equal(blob[0, :, 20, 20], [10, 20, 30])
        np.testing.assert_array_equal(blob[0, :, 415, 20], [114, 114, 114])
        np.testing.assert_array_equal(source, before)

    def test_empty_detections_are_float64_and_outputs_do_not_alias_session(self):
        self.runtime.output = np.zeros((1, 3549, 85), dtype=np.float32)
        detector = self.detector()
        result = detector.detect(np.zeros((60, 100, 3), np.uint8))
        self.assertEqual(result.shape, (0, 5))
        self.assertEqual(result.dtype, np.float64)
        self.runtime.output = raw_head()
        frame = np.zeros((720, 1280, 3), np.uint8)
        result = detector.detect(frame)
        result[:] = np.nan
        fresh = detector.detect(frame)
        self.assertEqual(fresh.shape, (1, 5))
        self.assertTrue(np.isfinite(fresh).all())
        self.assertAlmostEqual(fresh[0, 4], .72, places=5)

    def test_invalid_frames_fail_before_calling_the_runtime_session(self):
        detector = self.detector()
        session = self.runtime.sessions[0]
        warmup_calls = len(session.runs)
        for frame in (None, np.zeros((10, 10), np.uint8),
                      np.zeros((0, 10, 3), np.uint8),
                      np.zeros((10, 10, 4), np.uint8),
                      np.zeros((10, 10, 3), np.float32)):
            with self.subTest(shape=getattr(frame, 'shape', None)), self.assertRaises(ValueError):
                detector.detect(frame)
        self.assertEqual(len(session.runs), warmup_calls)

    def test_gpu_forward_failure_never_switches_to_cpu_or_returns_stale_boxes(self):
        detector = self.detector(backend="auto", device="cuda")
        frame = np.zeros((720, 1280, 3), np.uint8)
        self.assertEqual(detector.detect(frame).shape, (1, 5))
        self.runtime.cuda_runtime_error = "device execution failed during video"
        with self.assertRaisesRegex(RuntimeError, "execution failed"):
            detector.detect(frame)
        self.assertEqual((detector.backend, detector.device), ("onnxruntime", "cuda"))
        self.assertEqual(len(self.runtime.sessions), 1)
        self.cv_loader.assert_not_called()

    def test_provenance_reports_effective_runtime_providers_and_requested_policy(self):
        detector = self.detector(backend="auto", device="auto")
        provenance = detector.provenance
        self.assertEqual(provenance["backend"], "onnxruntime")
        self.assertEqual(provenance["requested_backend"], "auto")
        self.assertEqual(provenance["requested_device"], "auto")
        self.assertEqual(provenance["runtime"], "ONNX Runtime")
        self.assertEqual(provenance["onnxruntime_version"], self.runtime.__version__)
        self.assertEqual(provenance["providers"], [CUDA, CPU])
        self.assertEqual(provenance["provider_options"][CUDA]["device_id"], "0")
        self.assertEqual(provenance["sha256"], detector_module.DETECTOR_MODEL_SHA256)
        self.assertFalse(provenance["fallback_reason"])
        self.assertNotIn("path", provenance)
        json.dumps(provenance)

    def test_invalid_backend_is_rejected_before_model_or_runtime_loading(self):
        with self.assertRaises(ValueError):
            self.detector(backend="unknown")
        self.model_loader.assert_not_called()
        self.loader.assert_not_called()
        self.cv_loader.assert_not_called()


if __name__ == "__main__":
    unittest.main()
