import logging
from typing import Dict, Any

logger = logging.getLogger("lumo.ai.telemetry")

class HardwareTelemetry:
    def __init__(self):
        self._nvml_initialized = False
        try:
            import pynvml
            pynvml.nvmlInit()
            self._nvml_initialized = True
            self.pynvml = pynvml
        except Exception:
            logger.info("NVIDIA NVML not available or GPU not detected. Telemetry running in fallback mode.")

    def get_gpu_telemetry(self) -> Dict[str, Any]:
        if not self._nvml_initialized:
            return {
                "gpu_detected": False,
                "status": "No NVIDIA GPU detected or NVML unavailable",
            }

        try:
            device_count = self.pynvml.nvmlDeviceGetCount()
            gpus = []
            for i in range(device_count):
                handle = self.pynvml.nvmlDeviceGetHandleByIndex(i)
                name = self.pynvml.nvmlDeviceGetName(handle)
                if isinstance(name, bytes):
                    name = name.decode("utf-8")
                mem_info = self.pynvml.nvmlDeviceGetMemoryInfo(handle)
                util = self.pynvml.nvmlDeviceGetUtilizationRates(handle)
                temp = self.pynvml.nvmlDeviceGetTemperature(handle, self.pynvml.NVML_TEMPERATURE_GPU)

                gpus.append({
                    "index": i,
                    "name": name,
                    "temperature_c": temp,
                    "utilization_gpu_pct": util.gpu,
                    "memory_used_mb": mem_info.used // (1024 * 1024),
                    "memory_total_mb": mem_info.total // (1024 * 1024),
                    "memory_free_mb": mem_info.free // (1024 * 1024),
                })
            return {"gpu_detected": True, "device_count": device_count, "gpus": gpus}
        except Exception as exc:
            logger.error(f"Error querying GPU telemetry: {exc}")
            return {"gpu_detected": True, "error": str(exc)}

hardware_telemetry = HardwareTelemetry()
