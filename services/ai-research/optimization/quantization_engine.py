from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional, Tuple

QuantFormat = Literal["int8_sym", "int4_group_asym", "awq_int4", "nf4", "fp8_e4m3"]

# Exact 16-level QLoRA NormalFloat4 (NF4) quantiles in [-1.0, 1.0]
NF4_CODEBOOK: Tuple[float, ...] = (
    -1.0,
    -0.6961928009986877,
    -0.5250730514526367,
    -0.39491748809814453,
    -0.28444138169288635,
    -0.18477343022823334,
    -0.09105003625154495,
    0.0,
    0.07958029955625534,
    0.16093020141124725,
    0.24611230194568634,
    0.33791524171829224,
    0.44070982933044434,
    0.5626170039176941,
    0.7229568362236023,
    1.0,
)


@dataclass
class QuantizedTensorBlock:
    quant_format: QuantFormat
    group_size: int
    quantized_values: List[List[int]]
    scales: List[float]
    zero_points: List[int]
    awq_channel_scales: List[float] = field(default_factory=list)
    original_bytes: int = 0
    compressed_bytes: int = 0
    compression_ratio: float = 1.0
    mse_error: float = 0.0
    sqnr_db: float = 0.0


class QuantizationEngine:
    """
    Production Post-Training Quantization (PTQ) engine supporting AWQ Salient-Channel
    Scaling, Group-wise INT4/INT8, NormalFloat4 (NF4), and FP8.
    """

    def __init__(self, group_size: int = 64, awq_alpha: float = 0.50) -> None:
        self.group_size = max(4, group_size)
        self.awq_alpha = max(0.0, min(1.0, awq_alpha))

    def quantize_weight_vector(
        self,
        weights: List[float],
        quant_format: QuantFormat = "awq_int4",
        activation_magnitudes: Optional[List[float]] = None,
    ) -> QuantizedTensorBlock:
        if not weights:
            raise ValueError("Weight vector cannot be empty.")

        n = len(weights)
        awq_scales = [1.0] * n
        working_weights = list(weights)

        # AWQ: Protect salient channels by scaling W_j * s_j before quantization where s_j = |X_j|^alpha
        if quant_format == "awq_int4" and activation_magnitudes and len(activation_magnitudes) == n:
            mean_act = sum(abs(a) for a in activation_magnitudes) / float(n) or 1.0
            awq_scales = [
                max(0.25, min(4.0, math.pow((abs(a) / mean_act) + 1e-5, self.awq_alpha)))
                for a in activation_magnitudes
            ]
            working_weights = [w * s for w, s in zip(weights, awq_scales)]

        groups = [
            working_weights[i : i + self.group_size]
            for i in range(0, n, self.group_size)
        ]

        q_groups: List[List[int]] = []
        scales: List[float] = []
        zero_points: List[int] = []
        reconstructed_flat: List[float] = []

        for g in groups:
            if quant_format == "nf4":
                absmax = max((abs(v) for v in g), default=1e-8) or 1e-8
                q_idxs = [
                    min(range(16), key=lambda k: abs((v / absmax) - NF4_CODEBOOK[k]))
                    for v in g
                ]
                deq = [NF4_CODEBOOK[idx] * absmax for idx in q_idxs]
                q_groups.append(q_idxs)
                scales.append(round(absmax, 6))
                zero_points.append(0)
                reconstructed_flat.extend(deq)

            elif quant_format in ("int4_group_asym", "awq_int4"):
                w_min = min(g)
                w_max = max(g)
                scale = (w_max - w_min) / 15.0 if (w_max - w_min) > 1e-8 else 1e-8
                zp = int(round(-w_min / scale))
                zp = max(0, min(15, zp))
                q_vals = [max(0, min(15, int(round(v / scale) + zp))) for v in g]
                deq = [(q - zp) * scale for q in q_vals]
                q_groups.append(q_vals)
                scales.append(round(scale, 6))
                zero_points.append(zp)
                reconstructed_flat.extend(deq)

            elif quant_format == "int8_sym":
                absmax = max((abs(v) for v in g), default=1e-8) or 1e-8
                scale = absmax / 127.0
                q_vals = [max(-127, min(127, int(round(v / scale)))) for v in g]
                deq = [q * scale for q in q_vals]
                q_groups.append(q_vals)
                scales.append(round(scale, 6))
                zero_points.append(0)
                reconstructed_flat.extend(deq)

            else:  # fp8_e4m3 simulated dynamic range [-448, 448]
                absmax = max((abs(v) for v in g), default=1e-8) or 1e-8
                scale = absmax / 448.0
                q_vals = [max(-448, min(448, int(round(v / scale)))) for v in g]
                deq = [q * scale for q in q_vals]
                q_groups.append(q_vals)
                scales.append(round(scale, 6))
                zero_points.append(0)
                reconstructed_flat.extend(deq)

        # Undo AWQ channel scaling on dequantized reconstruction
        if quant_format == "awq_int4":
            reconstructed_flat = [
                r / s for r, s in zip(reconstructed_flat, awq_scales)
            ]

        mse, sqnr_db = self._compute_error_metrics(weights, reconstructed_flat)

        orig_bytes = n * 2  # FP16/BF16 baseline = 2 bytes per weight
        bits_per_weight = 4 if "4" in quant_format else 8
        weight_bytes = math.ceil((n * bits_per_weight) / 8.0)
        overhead_bytes = len(scales) * 3  # FP16 scale + 1B zero-point per group
        comp_bytes = max(1, weight_bytes + overhead_bytes)
        comp_ratio = round(orig_bytes / float(comp_bytes), 3)

        return QuantizedTensorBlock(
            quant_format=quant_format,
            group_size=self.group_size,
            quantized_values=q_groups,
            scales=scales,
            zero_points=zero_points,
            awq_channel_scales=[round(s, 4) for s in awq_scales],
            original_bytes=orig_bytes,
            compressed_bytes=comp_bytes,
            compression_ratio=comp_ratio,
            mse_error=mse,
            sqnr_db=sqnr_db,
        )

    @staticmethod
    def _compute_error_metrics(
        original: List[float], reconstructed: List[float]
    ) -> Tuple[float, float]:
        n = len(original)
        signal_power = sum(w * w for w in original) / float(n)
        noise_power = sum((w - r) ** 2 for w, r in zip(original, reconstructed)) / float(n)
        if noise_power <= 1e-12:
            return 0.0, 99.0
        sqnr = 10.0 * math.log10(max(1e-12, signal_power) / noise_power)
        return round(noise_power, 7), round(sqnr, 2)
