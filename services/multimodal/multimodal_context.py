from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple


@dataclass
class MultimodalContentBlock:
    modality: str  # "text", "image", "audio", "video", "document"
    content_summary: str
    estimated_tokens: int
    grid_thw: Tuple[int, int, int] = (1, 1, 1)  # (Temporal, Height, Width) for 3D-RoPE
    salience: float = 0.85


@dataclass
class AssembledMultimodalContext:
    formatted_prompt: str
    rope_3d_positions: List[Tuple[int, int, int]]
    total_tokens_used: int
    token_breakdown_by_modality: Dict[str, int]
    dropped_blocks_count: int = 0


class MultimodalContextAssembler:
    """
    Packs interleaved text, AnyRes images, audio transcripts, and video timelines
    into a bounded context window and generates 3D-RoPE (t, h, w) position indices.
    """

    MODALITY_TAGS: Dict[str, Tuple[str, str]] = {
        "image": ("<|vision_start|>", "<|vision_end|>"),
        "audio": ("<|audio_start|>", "<|audio_end|>"),
        "video": ("<|video_start|>", "<|video_end|>"),
        "document": ("<|doc_start|>", "<|doc_end|>"),
        "text": ("", ""),
    }

    def __init__(self, max_context_tokens: int = 8192) -> None:
        self.max_context_tokens = max_context_tokens

    def assemble_context(
        self, blocks: List[MultimodalContentBlock]
    ) -> AssembledMultimodalContext:
        used_tokens = 0
        dropped = 0
        breakdown: Dict[str, int] = {}
        prompt_parts: List[str] = []
        rope_positions: List[Tuple[int, int, int]] = []
        t_cursor = 0

        for blk in blocks:
            if used_tokens + blk.estimated_tokens > self.max_context_tokens and blk.modality != "text":
                dropped += 1
                continue

            start_tag, end_tag = self.MODALITY_TAGS.get(blk.modality, ("", ""))
            wrapped = f"{start_tag}{blk.content_summary}{end_tag}" if start_tag else blk.content_summary
            prompt_parts.append(wrapped)

            used_tokens += blk.estimated_tokens
            breakdown[blk.modality] = breakdown.get(blk.modality, 0) + blk.estimated_tokens

            # Generate 3D-RoPE (t, h, w) coordinate indices for this block
            t_dim, h_dim, w_dim = blk.grid_thw
            for dt in range(max(1, t_dim)):
                for dh in range(max(1, h_dim)):
                    for dw in range(max(1, w_dim)):
                        rope_positions.append((t_cursor + dt, dh, dw))
            t_cursor += max(1, t_dim)

        return AssembledMultimodalContext(
            formatted_prompt="\n\n".join(prompt_parts),
            rope_3d_positions=rope_positions,
            total_tokens_used=used_tokens,
            token_breakdown_by_modality=breakdown,
            dropped_blocks_count=dropped,
        )
