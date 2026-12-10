"""Read system CPU, physical memory, and NVIDIA GPU utilization."""
import ctypes
from dataclasses import dataclass
from math import isfinite
import os
from pathlib import Path

try:
    import psutil
except ImportError:
    psutil = None

READ_ERRORS = (AttributeError, OSError, RuntimeError, TypeError, ValueError)
if psutil is not None:
    READ_ERRORS += (psutil.Error,)


@dataclass(frozen=True)
class HostLoad:
    cpu: float | None = None
    gpu: float | None = None
    dram: float | None = None

    def readings(self):
        return (('CPU', self.cpu), ('GPU', self.gpu), ('記憶體', self.dram))


class NvidiaUtilization(ctypes.Structure):
    _fields_ = [('gpu', ctypes.c_uint), ('memory', ctypes.c_uint)]


class HostLoadMonitor:
    def __init__(self):
        self._nvml = None
        self._gpus = ()
        if psutil is not None:
            self._percent(psutil.cpu_percent)
        try:
            if os.name == 'nt':
                library = Path(os.environ.get('WINDIR', r'C:\Windows')) / 'System32' / 'nvml.dll'
                nvml = ctypes.WinDLL(str(library))
            else:
                nvml = ctypes.CDLL('libnvidia-ml.so.1')
            if nvml.nvmlInit_v2() != 0:
                return
            self._nvml = nvml
            count = ctypes.c_uint()
            if nvml.nvmlDeviceGetCount_v2(ctypes.byref(count)) != 0:
                self.close()
                return
            devices = []
            for index in range(count.value):
                handle = ctypes.c_void_p()
                if nvml.nvmlDeviceGetHandleByIndex_v2(index, ctypes.byref(handle)) != 0:
                    self.close()
                    return
                devices.append(handle)
            self._gpus = tuple(devices)
        except (OSError, AttributeError):
            self.close()

    @staticmethod
    def _percent(read):
        try:
            value = read()
            if isfinite(value) and 0 <= value <= 100:
                return value
        except READ_ERRORS:
            pass
        return None

    def _gpu_percent(self):
        if not self._gpus:
            return None
        readings = []
        for device in self._gpus:
            utilization = NvidiaUtilization()
            if self._nvml.nvmlDeviceGetUtilizationRates(device, ctypes.byref(utilization)) != 0:
                return None
            readings.append(utilization.gpu)
        return max(readings)

    def read(self):
        if psutil is None:
            return HostLoad(gpu=self._percent(self._gpu_percent))
        return HostLoad(self._percent(psutil.cpu_percent), self._percent(self._gpu_percent),
                        self._percent(lambda: psutil.virtual_memory().percent))

    def close(self):
        if self._nvml is not None:
            self._nvml.nvmlShutdown()
            self._nvml, self._gpus = None, ()
