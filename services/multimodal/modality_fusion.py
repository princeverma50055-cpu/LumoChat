from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class ModalityInputStream:
    modality: str  # "text", "vision", "audio", "video"
    embedding: List[float]
    confidence_reliability: float = 0.90


@dataclass
class CrossModalFusionResult:
    fused_embedding: List[float]
    modality_attention_weights: Dict[str, float]
    cross_modal_alignment_coherence: float
    dominant_modality: str


class CrossModalFusionEngine:
    """
    Fuses heterogeneous modality embeddings (Text, Vision, Audio, Video) using
    Reliability-Gated Scaled Dot-Product Attention and Hadamard Low-Rank Tensor Fusion.
    """

    def __init__(self, embedding_dim: int = 64) -> None:
        self.embedding_dim = embedding_dim

    def fuse_modalities(
        self, streams: List[ModalityInputStream]
    ) -> CrossModalFusionResult:
        if not streams:
            raise ValueError("At least one modality stream is required for fusion.")

        # 1. Pad or truncate all stream vectors to uniform embedding_dim
        normalized_streams: List[ModalityInputStream] = []
        for s in streams:
            vec = list(s.embedding[: self.embedding_dim])
            if len(vec) < self.embedding_dim:
                vec.extend([0.0] * (self.embedding_dim - len(vec)))
            normalized_streams.append(
                ModalityInputStream(
                    modality=s.modality,
                    embedding=vec,
                    confidence_reliability=max(0.05, min(1.0, s.confidence_reliability)),
                )
            )

        # Use text stream as primary query anchor Q if present; otherwise first stream
        anchor = next(
            (s for s in normalized_streams if s.modality == "text"),
            normalized_streams[0],
        )

        # 2. Compute Scaled Dot-Product Attention + Reliability Logit Bias
        scale = 1.0 / math.sqrt(float(self.embedding_dim))
        raw_logits: Dict[str, float] = {}

        for s in normalized_streams:
            dot = sum(q * k for q, k in zip(anchor.embedding, s.embedding)) * scale
            reliability_bias = math.log(s.confidence_reliability + 1e-6)
            raw_logits[s.modality] = dot + reliability_bias

        max_logit = max(raw_logits.values())
        exp_scores = {m: math.exp(l - max_logit) for m, l in raw_logits.items()}
        denom = sum(exp_scores.values()) or 1.0
        attn_weights = {m: round(v / denom, 4) for m, v in exp_scores.items()}

        # 3. Weighted Attention Sum + Low-Rank Hadamard Interaction Term
        weighted_sum = [0.0] * self.embedding_dim
        hadamard_prod = [1.0] * self.embedding_dim

        for s in normalized_streams:
            w = attn_weights[s.modality]
            for i in range(self.embedding_dim):
                weighted_sum[i] += w * s.embedding[i]
                hadamard_prod[i] *= (1.0 + 0.25 * s.embedding[i])

        fused = [0.85 * ws + 0.15 * (hp - 1.0) for ws, hp in zip(weighted_sum, hadamard_prod)]
        norm = math.sqrt(sum(v * v for v in fused)) or 1.0
        fused_unit = [round(v / norm, 6) for v in fused]

        # 4. Compute pairwise cross-modal cosine coherence
        coherence = self._compute_pairwise_coherence(normalized_streams)
        dominant = max(attn_weights.items(), key=lambda x: x[1])[0]

        return CrossModalFusionResult(
            fused_embedding=fused_unit,
            modality_attention_weights=attn_weights,
            cross_modal_alignment_coherence=coherence,
            dominant_modality=dominant,
        )

    @staticmethod
    def _compute_pairwise_coherence(streams: List[ModalityInputStream]) -> float:
        if len(streams) <= 1:
            return 1.0
        sims: List[float] = []
        for i in range(len(streams)):
            for j in range(i + 1, len(streams)):
                v1, v2 = streams[i].embedding, streams[j].embedding
                dot = sum(a * b for a, b in zip(v1, v2))
                n1 = math.sqrt(sum(a * a for a in v1)) or 1.0
                n2 = math.sqrt(sum(b * b for b in v2)) or 1.0
                sims.append((dot / (n1 * n2) + 1.0) / 2.0)
        return round(sum(sims) / float(len(sims)), 4)
