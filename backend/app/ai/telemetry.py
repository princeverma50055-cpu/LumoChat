from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
import logging
import threading
from typing import Any, Dict, List, Optional

logger = logging.getLogger("lumo.ai.telemetry")


class HardwareTelemetry:
    def __init__(self) -> None:
        self._nvml_initialized = False
        try:
            import pynvml

            pynvml.nvmlInit()
            self._nvml_initialized = True
            self.pynvml = pynvml
        except Exception:
            logger.info(
                "NVIDIA NVML not available or GPU not detected. Telemetry running in fallback mode."
            )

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
                temp = self.pynvml.nvmlDeviceGetTemperature(
                    handle, self.pynvml.NVML_TEMPERATURE_GPU
                )

                gpus.append(
                    {
                        "index": i,
                        "name": name,
                        "temperature_c": temp,
                        "utilization_gpu_pct": util.gpu,
                        "memory_used_mb": mem_info.used // (1024 * 1024),
                        "memory_total_mb": mem_info.total // (1024 * 1024),
                        "memory_free_mb": mem_info.free // (1024 * 1024),
                    }
                )
            return {"gpu_detected": True, "device_count": device_count, "gpus": gpus}
        except Exception as exc:
            logger.error("Error querying GPU telemetry: %s", exc)
            return {"gpu_detected": True, "error": str(exc)}


class InferenceUsageTracker:
    """
    Thread-safe per-user and global inference usage tracker (Phase 3).
    Stores only numeric token/latency/tier telemetry — never stores API keys or raw prompts.
    """

    def __init__(self, max_recent_events: int = 200) -> None:
        self._lock = threading.Lock()
        self._max_recent = max_recent_events
        self._by_user: Dict[str, Dict[str, Any]] = {}
        self._global: Dict[str, Any] = self._empty_bucket()

    @staticmethod
    def _empty_bucket() -> Dict[str, Any]:
        return {
            "total_requests": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "reasoning_tokens": 0,
            "total_tokens": 0,
            "total_continuations": 0,
            "total_latency_ms": 0.0,
            "by_tier": {},
        }

    def record(
        self,
        *,
        user_id: str,
        model_slug: str,
        upstream_model: str = "",
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        reasoning_tokens: int = 0,
        total_latency_ms: float = 0.0,
        continuation_count: int = 0,
        finish_reason: str = "stop",
        request_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        uid = str(user_id or "anonymous").strip() or "anonymous"
        tier = str(model_slug or "lumo-pro").strip().lower()
        p_tok = max(0, int(prompt_tokens or 0))
        c_tok = max(0, int(completion_tokens or 0))
        r_tok = max(0, int(reasoning_tokens or 0))
        tot_tok = p_tok + c_tok + r_tok
        lat = max(0.0, float(total_latency_ms or 0.0))
        conts = max(0, int(continuation_count or 0))

        event = {
            "request_id": request_id or "",
            "model_slug": tier,
            "upstream_model": str(upstream_model or ""),
            "prompt_tokens": p_tok,
            "completion_tokens": c_tok,
            "reasoning_tokens": r_tok,
            "total_tokens": tot_tok,
            "continuation_count": conts,
            "finish_reason": str(finish_reason or "stop"),
            "latency_ms": round(lat, 2),
            "recorded_at": datetime.now(timezone.utc).isoformat(),
        }

        with self._lock:
            for bucket in (self._global, self._ensure_user_bucket(uid)):
                bucket["total_requests"] += 1
                bucket["prompt_tokens"] += p_tok
                bucket["completion_tokens"] += c_tok
                bucket["reasoning_tokens"] += r_tok
                bucket["total_tokens"] += tot_tok
                bucket["total_continuations"] += conts
                bucket["total_latency_ms"] = round(bucket["total_latency_ms"] + lat, 2)

                tier_map = bucket["by_tier"].setdefault(
                    tier,
                    {"requests": 0, "total_tokens": 0, "continuations": 0},
                )
                tier_map["requests"] += 1
                tier_map["total_tokens"] += tot_tok
                tier_map["continuations"] += conts

            self._by_user[uid]["recent"].append(event)

        return event

    def _ensure_user_bucket(self, uid: str) -> Dict[str, Any]:
        if uid not in self._by_user:
            b = self._empty_bucket()
            b["recent"] = deque(maxlen=self._max_recent)
            self._by_user[uid] = b
        return self._by_user[uid]

    def get_user_summary(self, user_id: str, recent_limit: int = 20) -> Dict[str, Any]:
        uid = str(user_id or "anonymous").strip() or "anonymous"
        with self._lock:
            b = self._by_user.get(uid)
            if not b:
                empty = self._empty_bucket()
                empty["user_id"] = uid
                empty["recent"] = []
                return empty
            recent_list: List[Dict[str, Any]] = list(b["recent"])[-max(1, recent_limit) :]
            return {
                "user_id": uid,
                "total_requests": b["total_requests"],
                "prompt_tokens": b["prompt_tokens"],
                "completion_tokens": b["completion_tokens"],
                "reasoning_tokens": b["reasoning_tokens"],
                "total_tokens": b["total_tokens"],
                "total_continuations": b["total_continuations"],
                "total_latency_ms": b["total_latency_ms"],
                "by_tier": {k: dict(v) for k, v in b["by_tier"].items()},
                "recent": recent_list,
            }

    def get_global_summary(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "active_users_tracked": len(self._by_user),
                "total_requests": self._global["total_requests"],
                "prompt_tokens": self._global["prompt_tokens"],
                "completion_tokens": self._global["completion_tokens"],
                "reasoning_tokens": self._global["reasoning_tokens"],
                "total_tokens": self._global["total_tokens"],
                "total_continuations": self._global["total_continuations"],
                "by_tier": {k: dict(v) for k, v in self._global["by_tier"].items()},
            }

    def reset(self) -> None:
        with self._lock:
            self._by_user.clear()
            self._global = self._empty_bucket()


hardware_telemetry = HardwareTelemetry()
usage_tracker = InferenceUsageTracker()
