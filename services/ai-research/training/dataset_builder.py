from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

try:  # dual-import-guard
    from .tokenizer_trainer import LumoByteLevelBPETrainer
except ImportError:
    from tokenizer_trainer import LumoByteLevelBPETrainer


@dataclass
class PackedTrainingSequence:
    sequence_id: str
    input_ids: List[int]
    labels: List[int]
    document_boundary_positions: List[int] = field(default_factory=list)
    source_domains: List[str] = field(default_factory=list)
    difficulty_score: float = 0.50


@dataclass
class DatasetBuildSummary:
    total_packed_sequences: int
    train_sequences: int
    val_sequences: int
    test_sequences: int
    context_length: int
    total_tokens_packed: int
    packing_efficiency_pct: float
    domain_distribution: Dict[str, int]


class LumoDatasetBuilder:
    """
    Packs variable-length tokenized documents into fixed-length context windows
    separated by <|end_of_text|> and <|begin_of_text|> tokens with zero pad waste.
    """

    def __init__(
        self,
        tokenizer: LumoByteLevelBPETrainer,
        context_length: int = 2048,
        val_ratio: float = 0.05,
        test_ratio: float = 0.05,
    ) -> None:
        self.tokenizer = tokenizer
        self.context_length = max(16, context_length)
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio

    def build_packed_dataset(
        self,
        cleaned_docs: List[Dict[str, Any]],
    ) -> Tuple[Dict[str, List[PackedTrainingSequence]], DatasetBuildSummary]:
        token_stream: List[int] = []
        boundary_stream: List[int] = []
        domain_counts: Dict[str, int] = {}

        for doc in cleaned_docs:
            text = str(doc.get("text", "")).strip()
            if not text:
                continue
            domain = str(doc.get("domain", "general"))
            domain_counts[domain] = domain_counts.get(domain, 0) + 1

            doc_tokens = self.tokenizer.encode(text, add_bos=True, add_eos=True)
            start_offset = len(token_stream)
            token_stream.extend(doc_tokens)
            boundary_stream.append(start_offset)

        # Slice continuous token stream into (context_length + 1) windows for causal shift
        window_stride = self.context_length
        packed_sequences: List[PackedTrainingSequence] = []
        seq_idx = 0

        for pos in range(0, max(0, len(token_stream) - 1), window_stride):
            chunk = token_stream[pos : pos + self.context_length + 1]
            if len(chunk) < 4:
                continue

            # Pad final partial chunk if shorter than context_length + 1
            pad_id = 0
            if self.tokenizer.artifact and "<|pad|>" in self.tokenizer.artifact.special_tokens:
                pad_id = self.tokenizer.artifact.special_tokens["<|pad|>"]

            actual_tokens = len(chunk) - 1
            if len(chunk) < self.context_length + 1:
                pad_needed = (self.context_length + 1) - len(chunk)
                chunk = chunk + ([pad_id] * pad_needed)

            input_ids = chunk[:-1]
            labels = [
                (tok if i < actual_tokens else -100)
                for i, tok in enumerate(chunk[1:])
            ]

            local_boundaries = [
                b - pos for b in boundary_stream if pos <= b < pos + self.context_length
            ]
            difficulty = self._estimate_sequence_difficulty(input_ids)

            seq_idx += 1
            packed_sequences.append(
                PackedTrainingSequence(
                    sequence_id=f"seq_{seq_idx:06d}",
                    input_ids=input_ids,
                    labels=labels,
                    document_boundary_positions=local_boundaries,
                    source_domains=list(domain_counts.keys()),
                    difficulty_score=difficulty,
                )
            )

        splits = self._deterministic_split(packed_sequences)
        total_possible = max(1, len(packed_sequences) * self.context_length)
        efficiency = round(min(100.0, (len(token_stream) / float(total_possible)) * 100.0), 2)

        summary = DatasetBuildSummary(
            total_packed_sequences=len(packed_sequences),
            train_sequences=len(splits["train"]),
            val_sequences=len(splits["val"]),
            test_sequences=len(splits["test"]),
            context_length=self.context_length,
            total_tokens_packed=len(token_stream),
            packing_efficiency_pct=efficiency,
            domain_distribution=domain_counts,
        )
        return splits, summary

    def _deterministic_split(
        self, sequences: List[PackedTrainingSequence]
    ) -> Dict[str, List[PackedTrainingSequence]]:
        train: List[PackedTrainingSequence] = []
        val: List[PackedTrainingSequence] = []
        test: List[PackedTrainingSequence] = []

        for seq in sequences:
            h = int(hashlib.md5(seq.sequence_id.encode("utf-8")).hexdigest()[:8], 16) / float(0xFFFFFFFF)
            if h < self.test_ratio:
                test.append(seq)
            elif h < (self.test_ratio + self.val_ratio):
                val.append(seq)
            else:
                train.append(seq)

        # Ensure train split is never empty when at least 1 sequence exists
        if not train and (val or test):
            train.append((val or test).pop(0))

        return {"train": train, "val": val, "test": test}

    @staticmethod
    def _estimate_sequence_difficulty(input_ids: List[int]) -> float:
        if not input_ids:
            return 0.5
        unique_ratio = len(set(input_ids)) / float(len(input_ids))
        high_id_ratio = sum(1 for tid in input_ids if tid > 265) / float(len(input_ids))
        return round(min(1.0, max(0.1, 0.55 * unique_ratio + 0.45 * high_id_ratio)), 4)
