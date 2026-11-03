from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class StepTelemetryPoint:
    step: int
    loss: float
    perplexity: float
    grad_norm: float
    learning_rate: float
    tokens_per_sec: float
    mfu_percentage: float
    is_grad_spike: bool = False
    anomaly_warning: Optional[str] = None
    timestamp: float = field(default_factory=time.time)


class TrainingTelemetryMonitor:
    """
    Real-time training observer computing PaLM Model FLOPs Utilization (MFU),
    EMA smoothed loss, and Z-score gradient spike detection.
    """

    def __init__(
        self,
        model_params: int = 7_500_000_000,
        cluster_peak_tflops: float = 8 * 312.0,  # 8x A100 BF16 Peak TFLOPs
        grad_spike_z_threshold: float = 3.0,
    ) -> None:
        self.model_params = model_params
        self.cluster_peak_flops = cluster_peak_tflops * 1e12
        self.grad_spike_z_threshold = grad_spike_z_threshold
        self.history: List[StepTelemetryPoint] = []
        self._ema_loss: Optional[float] = None

    def record_step(
        self,
        step: int,
        loss: float,
        grad_norm: float,
        learning_rate: float,
        tokens_processed: int,
        step_duration_sec: float,
    ) -> StepTelemetryPoint:
        if math.isnan(loss) or math.isinf(loss):
            raise RuntimeError(f"Fatal NaN/Inf loss divergence detected at step {step}.")

        tps = round(tokens_processed / max(1e-4, step_duration_sec), 2)
        # PaLM MFU formula: 6 * N * tokens_per_sec (with activation checkpointing = 8 * N)
        achieved_flops = 6.0 * self.model_params * tps
        mfu_pct = round(min(100.0, (achieved_flops / self.cluster_peak_flops) * 100.0), 2)

        ppl = round(math.exp(min(20.0, loss)), 4)
        self._ema_loss = loss if self._ema_loss is None else (0.90 * self._ema_loss + 0.10 * loss)

        is_spike, warning = self._detect_gradient_anomaly(grad_norm)

        point = StepTelemetryPoint(
            step=step,
            loss=round(loss, 5),
            perplexity=ppl,
            grad_norm=round(grad_norm, 4),
            learning_rate=learning_rate,
            tokens_per_sec=tps,
            mfu_percentage=mfu_pct,
            is_grad_spike=is_spike,
            anomaly_warning=warning,
        )
        self.history.append(point)
        return point

    def get_summary_metrics(self) -> Dict[str, float | int]:
        if not self.history:
            return {"steps_logged": 0}
        recent = self.history[-20:]
        return {
            "steps_logged": len(self.history),
            "latest_loss": self.history[-1].loss,
            "ema_loss": round(self._ema_loss or 0.0, 5),
            "latest_perplexity": self.history[-1].perplexity,
            "mean_tokens_per_sec": round(sum(p.tokens_per_sec for p in recent) / len(recent), 2),
            "mean_mfu_percentage": round(sum(p.mfu_percentage for p in recent) / len(recent), 2),
            "total_grad_spikes": sum(1 for p in self.history if p.is_grad_spike),
        }

    def _detect_gradient_anomaly(self, grad_norm: float) -> tuple[bool, Optional[str]]:
        if len(self.history) < 5:
            return False, None
        window = [p.grad_norm for p in self.history[-25:]]
        mean_g = sum(window) / len(window)
        variance = sum((g - mean_g) ** 2 for g in window) / len(window)
        std_g = math.sqrt(variance) or 1e-4

        z_score = (grad_norm - mean_g) / std_g
        if z_score > self.grad_spike_z_threshold and grad_norm > 1.5:
            return (
                True,
                f"Gradient norm spike detected (grad_norm={grad_norm:.2f}, z={z_score:.2f}); recommend clipping or batch skip.",
            )
        return False, None
