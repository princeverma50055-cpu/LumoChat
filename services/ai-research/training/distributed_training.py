from __future__ import annotations

from dataclasses import dataclass
from typing import Dict


@dataclass
class DistributedClusterTopology:
    world_size: int = 8
    gpus_per_node: int = 8
    gpu_vram_gb: float = 80.0  # e.g., NVIDIA A100/H100 80GB
    gpu_peak_tflops_bf16: float = 312.0
    interconnect_bandwidth_gbps: float = 600.0  # NVLink / InfiniBand
    zero_stage: int = 3  # 0, 1 (Optimizer), 2 (Opt+Grad), 3 (FSDP Full Sharding)
    tensor_parallel_size: int = 2
    pipeline_parallel_size: int = 1
    activation_checkpointing: bool = True

    def __post_init__(self) -> None:
        tp_pp = self.tensor_parallel_size * self.pipeline_parallel_size
        if self.world_size % tp_pp != 0:
            raise ValueError(
                f"world_size ({self.world_size}) must be divisible by TP * PP ({tp_pp})."
            )

    @property
    def data_parallel_size(self) -> int:
        return self.world_size // (self.tensor_parallel_size * self.pipeline_parallel_size)


@dataclass
class DistributedMemoryAndThroughputPlan:
    data_parallel_degree: int
    tensor_parallel_degree: int
    pipeline_parallel_degree: int
    zero_stage: int
    per_gpu_weights_gb: float
    per_gpu_gradients_gb: float
    per_gpu_optimizer_states_gb: float
    per_gpu_activations_gb: float
    total_per_gpu_vram_gb: float
    vram_utilization_pct: float
    fits_in_vram: bool
    pipeline_bubble_fraction: float
    allreduce_comm_ms_per_step: float


class DistributedTrainingCoordinator:
    """
    Plans 3D Parallelism (FSDP ZeRO-1/2/3 + Tensor + Pipeline Parallelism)
    and verifies GPU memory constraints before launching distributed training jobs.
    """

    def __init__(self, topology: DistributedClusterTopology) -> None:
        self.topology = topology

    def build_execution_plan(
        self,
        total_parameters: int = 7_500_000_000,
        micro_batch_size: int = 2,
        gradient_accumulation_steps: int = 8,
        seq_len: int = 4096,
        hidden_size: int = 4096,
        num_layers: int = 32,
    ) -> DistributedMemoryAndThroughputPlan:
        dp = self.topology.data_parallel_size
        tp = self.topology.tensor_parallel_size
        pp = self.topology.pipeline_parallel_size
        model_parallel_ways = tp * pp

        # Mixed-precision training baseline bytes per parameter:
        # BF16 Weights (2B), BF16 Gradients (2B), FP32 Master Weights + FP32 Adam m & v (12B)
        raw_weight_bytes = total_parameters * 2.0
        raw_grad_bytes = total_parameters * 2.0
        raw_opt_bytes = total_parameters * 12.0

        # Apply ZeRO Stage 1/2/3 + TP/PP sharding factors
        opt_sharding = dp * model_parallel_ways if self.topology.zero_stage >= 1 else model_parallel_ways
        grad_sharding = dp * model_parallel_ways if self.topology.zero_stage >= 2 else model_parallel_ways
        weight_sharding = dp * model_parallel_ways if self.topology.zero_stage >= 3 else model_parallel_ways

        gb = float(1024**3)
        weights_gb = round((raw_weight_bytes / weight_sharding) / gb, 3)
        grads_gb = round((raw_grad_bytes / grad_sharding) / gb, 3)
        opt_gb = round((raw_opt_bytes / opt_sharding) / gb, 3)

        # Activation memory with FlashAttention-2 (linear in seq_len) & optional checkpointing
        layers_per_stage = num_layers / float(pp)
        if self.topology.activation_checkpointing:
            # Only boundary activations stored per layer: 2 * micro_batch * seq_len * hidden_size
            act_bytes = layers_per_stage * (2.0 * micro_batch_size * seq_len * hidden_size) / float(tp)
        else:
            act_bytes = layers_per_stage * (16.0 * micro_batch_size * seq_len * hidden_size) / float(tp)

        act_gb = round(act_bytes / gb, 3)
        cuda_context_overhead_gb = 1.85
        total_vram = round(weights_gb + grads_gb + opt_gb + act_gb + cuda_context_overhead_gb, 2)
        util_pct = round((total_vram / self.topology.gpu_vram_gb) * 100.0, 2)

        # 1F1B Pipeline bubble fraction: (PP - 1) / (num_microbatches + PP - 1)
        num_microbatches = gradient_accumulation_steps
        bubble = (
            round((pp - 1.0) / float(num_microbatches + pp - 1.0), 4)
            if pp > 1
            else 0.0
        )

        # Ring-AllReduce communication time estimate: 2 * (DP - 1) / DP * (payload / bandwidth)
        comm_factor = (2.0 * (dp - 1.0) / float(dp)) if dp > 1 else 0.0
        if self.topology.zero_stage == 3:
            comm_factor *= 1.5  # AllGather + ReduceScatter overhead
        comm_ms = round(
            (comm_factor * (raw_grad_bytes / float(tp * pp)) / (self.topology.interconnect_bandwidth_gbps * 1e9)) * 1000.0,
            2,
        )

        return DistributedMemoryAndThroughputPlan(
            data_parallel_degree=dp,
            tensor_parallel_degree=tp,
            pipeline_parallel_degree=pp,
            zero_stage=self.topology.zero_stage,
            per_gpu_weights_gb=weights_gb,
            per_gpu_gradients_gb=grads_gb,
            per_gpu_optimizer_states_gb=opt_gb,
            per_gpu_activations_gb=act_gb,
            total_per_gpu_vram_gb=total_vram,
            vram_utilization_pct=util_pct,
            fits_in_vram=(total_vram <= self.topology.gpu_vram_gb),
            pipeline_bubble_fraction=bubble,
            allreduce_comm_ms_per_step=comm_ms,
        )
