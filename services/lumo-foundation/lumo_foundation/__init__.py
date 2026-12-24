"""Hardware inspection and training preflight verification for LUMO Pro."""

from __future__ import annotations

from lumo_foundation.hardware.detect import (
    GPUDeviceInfo,
    HardwareProfile,
    PrecisionChoice,
    PreflightReport,
    detect_hardware,
    evaluate_training_preflight,
    resolve_device_and_precision,
)

__all__ = [
    "PrecisionChoice",
    "GPUDeviceInfo",
    "HardwareProfile",
    "PreflightReport",
    "detect_hardware",
    "resolve_device_and_precision",
    "evaluate_training_preflight",
]
