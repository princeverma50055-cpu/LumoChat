from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional

try:  # dual-import-guard
    from .tokenizer_trainer import LumoByteLevelBPETrainer
except ImportError:
    from tokenizer_trainer import LumoByteLevelBPETrainer

IGNORE_INDEX = -100


@dataclass
class InstructionConversationTurn:
    role: str  # "system", "user", "assistant", "tool"
    content: str
    loss_enabled: Optional[bool] = None  # Defaults to True only for "assistant"


@dataclass
class MaskedSFTExample:
    input_ids: List[int]
    labels: List[int]
    attention_mask: List[int]
    supervised_token_count: int
    total_token_count: int
    supervised_ratio: float


class InstructionTuningFormatter:
    """
    Formats multi-turn conversations into LUMO ChatML format, masks prompt/user
    tokens with -100, and computes NEFTune embedding noise scales.
    """

    def __init__(
        self,
        tokenizer: LumoByteLevelBPETrainer,
        max_seq_len: int = 4096,
        neftune_noise_alpha: float = 5.0,
    ) -> None:
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.neftune_noise_alpha = neftune_noise_alpha

    def build_masked_sft_example(
        self, turns: List[InstructionConversationTurn]
    ) -> MaskedSFTExample:
        input_ids: List[int] = []
        loss_mask: List[bool] = []

        # Prepend BOS token
        bos_ids = self.tokenizer.encode("<|begin_of_text|>")
        input_ids.extend(bos_ids)
        loss_mask.extend([False] * len(bos_ids))

        for turn in turns:
            role_norm = turn.role.strip().lower()
            train_on_turn = (
                turn.loss_enabled
                if turn.loss_enabled is not None
                else (role_norm == "assistant")
            )

            header_str = f"<|im_start|>{role_norm}\n"
            body_str = f"{turn.content.strip()}<|im_end|>\n"

            header_ids = self.tokenizer.encode(header_str)
            body_ids = self.tokenizer.encode(body_str)

            # Never compute loss on role headers (<|im_start|>assistant\n)
            input_ids.extend(header_ids)
            loss_mask.extend([False] * len(header_ids))

            # Compute loss on body + <|im_end|> only if train_on_turn is True
            input_ids.extend(body_ids)
            loss_mask.extend([train_on_turn] * len(body_ids))

            if len(input_ids) >= self.max_seq_len + 1:
                break

        # Truncate to max_seq_len + 1 for causal next-token shifting
        input_ids = input_ids[: self.max_seq_len + 1]
        loss_mask = loss_mask[: self.max_seq_len + 1]

        shifted_inputs = input_ids[:-1]
        shifted_targets = input_ids[1:]
        shifted_mask = loss_mask[1:]

        labels = [
            (target_id if keep else IGNORE_INDEX)
            for target_id, keep in zip(shifted_targets, shifted_mask)
        ]
        attention_mask = [1] * len(shifted_inputs)
        sup_count = sum(1 for lbl in labels if lbl != IGNORE_INDEX)
        total_count = max(1, len(labels))

        return MaskedSFTExample(
            input_ids=shifted_inputs,
            labels=labels,
            attention_mask=attention_mask,
            supervised_token_count=sup_count,
            total_token_count=total_count,
            supervised_ratio=round(sup_count / float(total_count), 4),
        )

    def compute_neftune_noise_magnitude(
        self, seq_len: int, hidden_size: int = 4096
    ) -> float:
        """Computes NEFTune uniform noise bound: alpha / sqrt(seq_len * hidden_size)."""
        if self.neftune_noise_alpha <= 0 or seq_len <= 0 or hidden_size <= 0:
            return 0.0
        return round(self.neftune_noise_alpha / math.sqrt(float(seq_len * hidden_size)), 6)

    def apply_neftune_to_embedding_vector(
        self, embedding: List[float], seq_len: int, seed: int = 42
    ) -> List[float]:
        mag = self.compute_neftune_noise_magnitude(seq_len, len(embedding))
        rng = random.Random(seed)
        return [round(v + rng.uniform(-mag, mag), 6) for v in embedding]
