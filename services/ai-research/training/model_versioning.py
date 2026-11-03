from __future__ import annotations

import hashlib
import json
import math
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional

LifecycleStage = Literal["experimental", "staging", "canary", "production", "archived"]


@dataclass
class RegisteredModelVersion:
    version_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    model_family: str = "LUMO-1-7B"
    semantic_version: str = "1.0.0"
    stage: LifecycleStage = "experimental"
    parent_version_id: Optional[str] = None
    training_recipe: str = "pretrain+sft+simpo"
    dataset_fingerprint: str = ""
    weights_sha256: str = ""
    benchmarks: Dict[str, float] = field(default_factory=dict)
    created_at_ts: float = field(default_factory=time.time)


class LumoModelVersionRegistry:
    """
    Manages model lineage, benchmark-gated production promotion,
    and SLERP / TIES weight merging across LUMO checkpoints.
    """

    PRODUCTION_MIN_THRESHOLDS: Dict[str, float] = {
        "mmlu_5shot": 68.0,
        "gsm8k_cot": 72.0,
        "humaneval_pass_at_1": 65.0,
    }

    def __init__(self) -> None:
        self._versions: Dict[str, RegisteredModelVersion] = {}

    def register_version(
        self,
        model_family: str,
        semantic_version: str,
        training_recipe: str,
        dataset_fingerprint: str,
        weights_dict: Dict[str, List[float]],
        benchmarks: Dict[str, float],
        parent_version_id: Optional[str] = None,
    ) -> RegisteredModelVersion:
        serialized = json.dumps(weights_dict, sort_keys=True).encode("utf-8")
        sha_digest = hashlib.sha256(serialized).hexdigest()

        version = RegisteredModelVersion(
            model_family=model_family,
            semantic_version=semantic_version,
            stage="experimental",
            parent_version_id=parent_version_id,
            training_recipe=training_recipe,
            dataset_fingerprint=dataset_fingerprint,
            weights_sha256=sha_digest,
            benchmarks=benchmarks,
        )
        self._versions[version.version_id] = version
        return version

    def promote_to_stage(
        self, version_id: str, target_stage: LifecycleStage
    ) -> RegisteredModelVersion:
        ver = self._versions.get(version_id)
        if ver is None:
            raise KeyError(f"Model version '{version_id}' not found.")

        if target_stage in ("canary", "production"):
            for metric_name, min_val in self.PRODUCTION_MIN_THRESHOLDS.items():
                actual = ver.benchmarks.get(metric_name, 0.0)
                if actual < min_val:
                    raise ValueError(
                        f"Promotion to '{target_stage}' blocked: {metric_name}={actual} "
                        f"is below required gate threshold {min_val}."
                    )

        # Demote prior production model of the same family to archived
        if target_stage == "production":
            for other in self._versions.values():
                if (
                    other.model_family == ver.model_family
                    and other.stage == "production"
                    and other.version_id != ver.version_id
                ):
                    other.stage = "archived"

        ver.stage = target_stage
        return ver

    @staticmethod
    def slerp_merge_vectors(
        vec_a: List[float], vec_b: List[float], t: float = 0.5
    ) -> List[float]:
        """
        Spherical Linear Interpolation (SLERP) between two model parameter vectors:
        slerp(v0, v1, t) = (sin((1-t)*omega)/sin(omega))*v0 + (sin(t*omega)/sin(omega))*v1
        """
        if len(vec_a) != len(vec_b):
            raise ValueError("Parameter vectors must have identical length for SLERP merge.")

        norm_a = math.sqrt(sum(x * x for x in vec_a)) or 1e-8
        norm_b = math.sqrt(sum(y * y for y in vec_b)) or 1e-8

        unit_a = [x / norm_a for x in vec_a]
        unit_b = [y / norm_b for y in vec_b]

        dot = max(-1.0, min(1.0, sum(x * y for x, y in zip(unit_a, unit_b))))
        omega = math.acos(dot)

        if abs(omega) < 1e-5:
            # Fallback to linear interpolation (LERP) when vectors are nearly collinear
            return [round((1.0 - t) * a + t * b, 6) for a, b in zip(vec_a, vec_b)]

        sin_omega = math.sin(omega)
        coeff_a = math.sin((1.0 - t) * omega) / sin_omega
        coeff_b = math.sin(t * omega) / sin_omega
        interp_norm = (1.0 - t) * norm_a + t * norm_b

        return [
            round((coeff_a * ua + coeff_b * ub) * interp_norm, 6)
            for ua, ub in zip(unit_a, unit_b)
        ]
