"""Hardware detection and preflight sufficiency assessment for LUMO Pro."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import torch

from lumo_foundation.model.config import LumoProConfig

PrecisionChoice = Literal["auto", "fp32", "bf16", "fp16"]


@dataclass(frozen=True)
class GPUDeviceInfo:
    index: int
    name: str
    total_vram_gb: float
    compute_capability: str
    bf16_supported: bool


@dataclass(frozen=True)
class HardwareProfile:
    os_name: str
    os_release: str
    architecture: str
    python_version: str
    pytorch_version: str
    cpu_cores_logical: int
    ram_total_gb: float | None
    ram_available_gb: float | None
    disk_free_gb: float
    disk_path: str
    cuda_available: bool
    cuda_version: str | None
    mps_available: bool
    gpu_count: int
    gpus: list[GPUDeviceInfo]
    supported_precisions: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PreflightReport:
    passed: bool
    selected_device: str
    selected_precision: str
    estimated_model_params: int
    estimated_training_memory_gb: float
    hardware: HardwareProfile
    warnings: list[str] = field(default_factory=list)
    blocking_issues: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["hardware"] = self.hardware.to_dict()
        return data


def _detect_ram_gb() -> tuple[float | None, float | None]:
    """Detect total and available system RAM without external dependencies."""
    gb = 1024.0 ** 3

    # Linux /proc/meminfo
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        total_kb: int | None = None
        avail_kb: int | None = None
        try:
            for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("MemTotal:"):
                    total_kb = int(line.split()[1])
                elif line.startswith("MemAvailable:"):
                    avail_kb = int(line.split()[1])
            total_gb = round((total_kb * 1024) / gb, 2) if total_kb else None
            avail_gb = round((avail_kb * 1024) / gb, 2) if avail_kb else None
            return total_gb, avail_gb
        except (OSError, ValueError, IndexError):
            pass

    # macOS sysctl fallback
    if sys.platform == "darwin":
        try:
            out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip()
            return round(int(out) / gb, 2), None
        except (OSError, ValueError, subprocess.SubprocessError):
            return None, None

    # POSIX sysconf fallback
    if hasattr(os, "sysconf"):
        try:
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            if isinstance(pages, int) and isinstance(page_size, int) and pages > 0:
                return round((pages * page_size) / gb, 2), None
        except (ValueError, OSError):
            pass

    return None, None


def detect_hardware(storage_path: str | Path = ".") -> HardwareProfile:
    """Inspect real host CPU, RAM, storage, CUDA/GPU, and precision support."""
    target_path = Path(storage_path).resolve()
    probe_path = target_path if target_path.exists() else Path(".").resolve()
    disk = shutil.disk_usage(probe_path)
    disk_free_gb = round(disk.free / (1024.0 ** 3), 2)

    ram_total_gb, ram_available_gb = _detect_ram_gb()
    cuda_avail = bool(torch.cuda.is_available())
    mps_avail = bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available())

    gpus: list[GPUDeviceInfo] = []
    bf16_cuda = False
    if cuda_avail:
        try:
            bf16_cuda = bool(torch.cuda.is_bf16_supported())
        except Exception:
            bf16_cuda = False

        for idx in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(idx)
            gpus.append(
                GPUDeviceInfo(
                    index=idx,
                    name=str(props.name),
                    total_vram_gb=round(props.total_memory / (1024.0 ** 3), 2),
                    compute_capability=f"{props.major}.{props.minor}",
                    bf16_supported=bf16_cuda and props.major >= 8,
                )
            )

    supported_precisions = ["fp32"]
    if cuda_avail:
        supported_precisions.append("fp16")
        if bf16_cuda:
            supported_precisions.append("bf16")
    else:
        # CPU supports bfloat16 ops in PyTorch 2.2+, though fp32 is default for accuracy/speed
        supported_precisions.append("bf16")

    return HardwareProfile(
        os_name=platform.system(),
        os_release=platform.release(),
        architecture=platform.machine(),
        python_version=platform.python_version(),
        pytorch_version=torch.__version__,
        cpu_cores_logical=os.cpu_count() or 1,
        ram_total_gb=ram_total_gb,
        ram_available_gb=ram_available_gb,
        disk_free_gb=disk_free_gb,
        disk_path=str(probe_path),
        cuda_available=cuda_avail,
        cuda_version=torch.version.cuda if cuda_avail else None,
        mps_available=mps_avail,
        gpu_count=len(gpus),
        gpus=gpus,
        supported_precisions=supported_precisions,
    )


def resolve_device_and_precision(
    requested_precision: PrecisionChoice,
    hardware: HardwareProfile,
    prefer_cpu: bool = False,
) -> tuple[torch.device, str, torch.dtype]:
    """Select an honest runtime device and dtype compatible with detected hardware."""
    if not prefer_cpu and hardware.cuda_available:
        device = torch.device("cuda:0")
        if requested_precision == "auto":
            if "bf16" in hardware.supported_precisions:
                return device, "bf16", torch.bfloat16
            return device, "fp16", torch.float16
        if requested_precision == "bf16":
            if "bf16" not in hardware.supported_precisions:
                raise ValueError(
                    "Precision 'bf16' requested, but detected CUDA GPU does not support BF16."
                )
            return device, "bf16", torch.bfloat16
        if requested_precision == "fp16":
            return device, "fp16", torch.float16
        return device, "fp32", torch.float32

    device = torch.device("cpu")
    if requested_precision == "fp16":
        raise ValueError(
            "Precision 'fp16' is unsupported for stable CPU training. Use 'fp32' or 'bf16'."
        )
    if requested_precision == "bf16":
        return device, "bf16", torch.bfloat16
    return device, "fp32", torch.float32


def estimate_training_memory_gb(
    model_config: LumoProConfig,
    batch_size: int,
    seq_len: int,
    precision: str,
    gradient_checkpointing: bool,
) -> float:
    """Conservative memory estimate (weights + grads + AdamW states + activations) in GB."""
    params = model_config.estimate_parameter_count()
    # Master weights (4B) + gradients (4B) + AdamW m/v (8B) = 16 bytes/param;
    # mixed precision adds 2 bytes/param for working cast copy
    bytes_per_param = 18 if precision in {"bf16", "fp16"} else 16
    static_bytes = params * bytes_per_param

    act_elem_bytes = 2 if precision in {"bf16", "fp16"} else 4
    layer_factor = 2.0 if gradient_checkpointing else float(model_config.num_hidden_layers)
    # Approximate hidden + attention + MLP activation footprint per token per stored layer
    tokens = batch_size * seq_len
    act_bytes = tokens * model_config.hidden_size * 10 * act_elem_bytes * layer_factor
    # Logits tensor (batch, seq_len, vocab_size) in fp32 for cross-entropy
    logits_bytes = tokens * model_config.vocab_size * 4

    total_bytes = static_bytes + act_bytes + logits_bytes
    return round(total_bytes / (1024.0 ** 3), 3)


def evaluate_training_preflight(
    model_config: LumoProConfig,
    batch_size: int,
    seq_len: int,
    precision: PrecisionChoice = "auto",
    gradient_checkpointing: bool = False,
    storage_path: str | Path = ".",
    allow_cpu_training: bool = False,
    min_free_disk_gb: float = 0.5,
) -> PreflightReport:
    """Verify whether available hardware can honestly execute the requested training config.

    Never silently shrinks the requested model size. Blocks or warns transparently.
    """
    hw = detect_hardware(storage_path=storage_path)
    warnings: list[str] = []
    blocking: list[str] = []

    try:
        device, resolved_prec, _ = resolve_device_and_precision(
            requested_precision=precision,
            hardware=hw,
            prefer_cpu=(not hw.cuda_available),
        )
    except ValueError as exc:
        return PreflightReport(
            passed=False,
            selected_device="cuda:0" if hw.cuda_available else "cpu",
            selected_precision=str(precision),
            estimated_model_params=model_config.estimate_parameter_count(),
            estimated_training_memory_gb=0.0,
            hardware=hw,
            warnings=warnings,
            blocking_issues=[str(exc)],
        )

    est_params = model_config.estimate_parameter_count()
    est_mem_gb = estimate_training_memory_gb(
        model_config=model_config,
        batch_size=batch_size,
        seq_len=seq_len,
        precision=resolved_prec,
        gradient_checkpointing=gradient_checkpointing,
    )

    if hw.disk_free_gb < min_free_disk_gb:
        blocking.append(
            f"Insufficient free disk space at {hw.disk_path}: {hw.disk_free_gb:.2f} GB free "
            f"(minimum required: {min_free_disk_gb:.2f} GB)."
        )

    if device.type == "cuda":
        vram_gb = hw.gpus[0].total_vram_gb
        if est_mem_gb > vram_gb * 0.92:
            blocking.append(
                f"Estimated training memory ({est_mem_gb:.2f} GB) exceeds safe VRAM budget "
                f"on {hw.gpus[0].name} ({vram_gb:.2f} GB). Reduce batch_size/seq_len, enable "
                "gradient_checkpointing, or use a smaller model configuration."
            )
        elif est_mem_gb > vram_gb * 0.75:
            warnings.append(
                f"Estimated memory ({est_mem_gb:.2f} GB) is >75% of VRAM ({vram_gb:.2f} GB); "
                "enable gradient_checkpointing if OOM occurs."
            )
    else:
        # CPU execution rules: allow tiny CPU test models (<5M params), require explicit flag for larger models
        if est_params >= 5_000_000 and not allow_cpu_training:
            blocking.append(
                f"No CUDA GPU detected, and requested model has {est_params:,} parameters. "
                "Pretraining a >=5M parameter foundation model on CPU is impractical. "
                "Use a CUDA GPU, select the 'tiny-cpu' preset for CPU pipeline tests, or pass "
                "--allow-cpu-training explicitly."
            )
        else:
            warnings.append(
                "Running on CPU (no CUDA GPU detected). Suitable for unit tests and tiny-cpu verification."
            )

        if hw.ram_available_gb is not None and est_mem_gb > hw.ram_available_gb * 0.85:
            blocking.append(
                f"Estimated memory ({est_mem_gb:.2f} GB) exceeds available system RAM "
                f"({hw.ram_available_gb:.2f} GB)."
            )

    return PreflightReport(
        passed=(len(blocking) == 0),
        selected_device=str(device),
        selected_precision=resolved_prec,
        estimated_model_params=est_params,
        estimated_training_memory_gb=est_mem_gb,
        hardware=hw,
        warnings=warnings,
        blocking_issues=blocking,
    )
