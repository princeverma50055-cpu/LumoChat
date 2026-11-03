from __future__ import annotations

import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Dict, List, Optional


@dataclass
class GPUVRAMAllocationSnapshot:
    total_vram_mb: float
    model_weights_mb: float
    kv_cache_allocated_mb: float
    lora_adapters_mb: float
    activation_scratchpad_mb: float
    free_vram_mb: float
    utilization_ratio: float
    pressure_state: str  # "normal", "high_watermark", "critical_oom_risk"


class GPUMemoryManager:
    """
    Manages GPU VRAM pools, high-watermark KV preemption, and an LRU cache
    of hot-swappable LoRA/DoRA adapters in GPU HBM.
    """

    def __init__(
        self,
        total_vram_mb: float = 24576.0,  # 24 GB GPU default
        model_weights_mb: float = 8192.0,
        activation_scratchpad_mb: float = 1536.0,
        max_lora_cache_mb: float = 1024.0,
        high_watermark_ratio: float = 0.88,
        critical_watermark_ratio: float = 0.96,
    ) -> None:
        self.total_vram_mb = total_vram_mb
        self.model_weights_mb = model_weights_mb
        self.activation_scratchpad_mb = activation_scratchpad_mb
        self.max_lora_cache_mb = max_lora_cache_mb
        self.high_watermark = high_watermark_ratio
        self.critical_watermark = critical_watermark_ratio

        self.sequence_kv_mb: Dict[str, float] = {}
        self.lora_lru_cache: OrderedDict[str, float] = OrderedDict()

    @property
    def current_kv_mb(self) -> float:
        return sum(self.sequence_kv_mb.values())

    @property
    def current_lora_mb(self) -> float:
        return sum(self.lora_lru_cache.values())

    @property
    def used_vram_mb(self) -> float:
        return (
            self.model_weights_mb
            + self.activation_scratchpad_mb
            + self.current_kv_mb
            + self.current_lora_mb
        )

    def allocate_sequence_kv(self, request_id: str, size_mb: float) -> bool:
        if self.used_vram_mb + size_mb > self.total_vram_mb * self.critical_watermark:
            return False
        self.sequence_kv_mb[request_id] = self.sequence_kv_mb.get(request_id, 0.0) + size_mb
        return True

    def release_sequence_kv(self, request_id: str) -> float:
        return self.sequence_kv_mb.pop(request_id, 0.0)

    def load_lora_adapter(self, adapter_id: str, adapter_size_mb: float = 64.0) -> List[str]:
        """Loads a LoRA adapter into GPU HBM, evicting LRU adapters if cache budget is exceeded."""
        evicted: List[str] = []
        if adapter_id in self.lora_lru_cache:
            self.lora_lru_cache.move_to_end(adapter_id)
            return evicted

        while (
            self.lora_lru_cache
            and (self.current_lora_mb + adapter_size_mb) > self.max_lora_cache_mb
        ):
            old_id, _ = self.lora_lru_cache.popitem(last=False)
            evicted.append(old_id)

        self.lora_lru_cache[adapter_id] = adapter_size_mb
        return evicted

    def select_preemption_victims(self, target_ratio: float = 0.80) -> List[str]:
        """Selects largest KV footprint sequences for swap/recompute preemption when above watermark."""
        victims: List[str] = []
        sorted_seqs = sorted(self.sequence_kv_mb.items(), key=lambda x: x[1], reverse=True)

        for req_id, _ in sorted_seqs:
            if (self.used_vram_mb / self.total_vram_mb) <= target_ratio:
                break
            self.sequence_kv_mb.pop(req_id, None)
            victims.append(req_id)

        return victims

    def snapshot(self) -> GPUVRAMAllocationSnapshot:
        used = self.used_vram_mb
        ratio = round(used / self.total_vram_mb, 4)
        if ratio >= self.critical_watermark:
            state = "critical_oom_risk"
        elif ratio >= self.high_watermark:
            state = "high_watermark"
        else:
            state = "normal"

        return GPUVRAMAllocationSnapshot(
            total_vram_mb=self.total_vram_mb,
            model_weights_mb=self.model_weights_mb,
            kv_cache_allocated_mb=round(self.current_kv_mb, 2),
            lora_adapters_mb=round(self.current_lora_mb, 2),
            activation_scratchpad_mb=self.activation_scratchpad_mb,
            free_vram_mb=round(max(0.0, self.total_vram_mb - used), 2),
            utilization_ratio=ratio,
            pressure_state=state,
        )
