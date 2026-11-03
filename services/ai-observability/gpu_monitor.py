from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class GPUDeviceTelemetry:
    gpu_index: int
    device_name: str = "NVIDIA A100-SXM4-80GB"
    sm_utilization_pct: float = 82.0
    hbm_used_mb: float = 54200.0
    hbm_total_mb: float = 81920.0
    temperature_celsius: float = 66.0
    power_draw_watts: float = 315.0
    power_limit_watts: float = 400.0
    ecc_single_bit_errors: int = 0
    ecc_double_bit_errors: int = 0
    nvlink_tx_gbps: float = 240.0


@dataclass
class GPUClusterHealthReport:
    num_gpus: int
    cluster_status: str  # "healthy", "thermal_throttling_risk", "ecc_hardware_fault"
    mean_sm_utilization_pct: float
    mean_hbm_utilization_pct: float
    max_temperature_celsius: float
    total_power_kilowatts: float
    energy_efficiency_tokens_per_joule: float
    unhealthy_gpu_indices: List[int] = field(default_factory=list)


class GPUHardwareMonitor:
    """
    Monitors GPU compute utilization, thermal throttling thresholds, ECC HBM
    memory faults, and energy efficiency (tokens generated per Joule).
    """

    THERMAL_THROTTLE_CELSIUS = 83.0

    def __init__(self) -> None:
        self._devices: Dict[int, GPUDeviceTelemetry] = {
            0: GPUDeviceTelemetry(gpu_index=0),
            1: GPUDeviceTelemetry(gpu_index=1, sm_utilization_pct=79.5, temperature_celsius=64.0),
        }

    def update_device_telemetry(self, telemetry: GPUDeviceTelemetry) -> None:
        self._devices[telemetry.gpu_index] = telemetry

    def evaluate_cluster_health(
        self, current_cluster_tokens_per_sec: float = 320.0
    ) -> GPUClusterHealthReport:
        devs = list(self._devices.values())
        if not devs:
            return GPUClusterHealthReport(0, "healthy", 0.0, 0.0, 0.0, 0.0, 0.0)

        unhealthy: List[int] = []
        has_ecc_fault = False
        has_thermal_risk = False

        for d in devs:
            if d.ecc_double_bit_errors > 0:
                has_ecc_fault = True
                unhealthy.append(d.gpu_index)
            elif d.temperature_celsius >= self.THERMAL_THROTTLE_CELSIUS:
                has_thermal_risk = True
                unhealthy.append(d.gpu_index)

        if has_ecc_fault:
            status = "ecc_hardware_fault"
        elif has_thermal_risk:
            status = "thermal_throttling_risk"
        else:
            status = "healthy"

        mean_sm = round(sum(d.sm_utilization_pct for d in devs) / float(len(devs)), 2)
        mean_hbm = round(
            sum((d.hbm_used_mb / max(1.0, d.hbm_total_mb)) * 100.0 for d in devs)
            / float(len(devs)),
            2,
        )
        max_temp = max(d.temperature_celsius for d in devs)
        total_watts = sum(d.power_draw_watts for d in devs)
        # 1 Watt = 1 Joule/sec -> tokens/sec divided by Watts = tokens/Joule
        tokens_per_joule = round(
            current_cluster_tokens_per_sec / max(1.0, total_watts), 4
        )

        return GPUClusterHealthReport(
            num_gpus=len(devs),
            cluster_status=status,
            mean_sm_utilization_pct=mean_sm,
            mean_hbm_utilization_pct=mean_hbm,
            max_temperature_celsius=max_temp,
            total_power_kilowatts=round(total_watts / 1000.0, 3),
            energy_efficiency_tokens_per_joule=tokens_per_joule,
            unhealthy_gpu_indices=unhealthy,
        )
