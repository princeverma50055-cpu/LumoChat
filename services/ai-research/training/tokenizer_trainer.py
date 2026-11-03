from __future__ import annotations

import json
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple


LUMO_SPECIAL_TOKENS: List[str] = [
    "<|pad|>",
    "<|begin_of_text|>",
    "<|end_of_text|>",
    "<|im_start|>",
    "<|im_end|>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
    "<|thought|>",
    "<|tool_call|>",
    "<|tool_result|>",
    "<|fim_prefix|>",
    "<|fim_middle|>",
    "<|fim_suffix|>",
]


@dataclass
class TokenizerMetrics:
    vocab_size: int
    num_merges: int
    chars_per_token: float
    bytes_per_token: float
    fertility_tokens_per_word: float
    unk_rate: float
    training_time_ms: float


@dataclass
class TrainedBPEArtifact:
    vocab: Dict[str, int]
    id_to_token: Dict[int, str]
    merges: List[Tuple[str, str]]
    special_tokens: Dict[str, int]
    metrics: TokenizerMetrics = field(
        default_factory=lambda: TokenizerMetrics(0, 0, 0.0, 0.0, 0.0, 0.0, 0.0)
    )


class LumoByteLevelBPETrainer:
    """
    Byte-Level BPE Tokenizer Trainer & Runtime Encoder/Decoder for LUMO models.
    Guarantees zero out-of-vocabulary (0% UNK) coverage over UTF-8 text and source code.
    """

    PRETOKENIZE_REGEX = re.compile(
        r"""'(?:[sdmt]|ll|ve|re)| ?[A-Za-z]+| ?[0-9]{1,3}| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+"""
    )

    def __init__(
        self,
        target_vocab_size: int = 4096,
        min_pair_frequency: int = 2,
        special_tokens: Optional[List[str]] = None,
    ) -> None:
        self.target_vocab_size = max(270, target_vocab_size)
        self.min_pair_frequency = max(1, min_pair_frequency)
        self.special_tokens_list = special_tokens or list(LUMO_SPECIAL_TOKENS)
        self.artifact: Optional[TrainedBPEArtifact] = None

    def train_from_iterator(self, corpus: List[str]) -> TrainedBPEArtifact:
        start_t = time.perf_counter()

        # 1. Initialize base 256 byte vocabulary + special tokens
        vocab: Dict[str, int] = {}
        special_map: Dict[str, int] = {}

        for sp_tok in self.special_tokens_list:
            vocab[sp_tok] = len(vocab)
            special_map[sp_tok] = vocab[sp_tok]

        for byte_val in range(256):
            byte_tok = f"<0x{byte_val:02X}>"
            if byte_tok not in vocab:
                vocab[byte_tok] = len(vocab)

        # 2. Pre-tokenize corpus into byte-symbol sequences with word counts
        word_freqs: Counter[Tuple[str, ...]] = Counter()
        for doc in corpus:
            for match in self.PRETOKENIZE_REGEX.finditer(doc):
                piece = match.group(0)
                raw_bytes = piece.encode("utf-8")
                symbol_tuple = tuple(f"<0x{b:02X}>" for b in raw_bytes)
                if symbol_tuple:
                    word_freqs[symbol_tuple] += 1

        merges: List[Tuple[str, str]] = []
        max_merges = self.target_vocab_size - len(vocab)

        # 3. Iteratively merge most frequent adjacent symbol pairs
        for _ in range(max(0, max_merges)):
            pair_counts: Dict[Tuple[str, str], int] = defaultdict(int)
            for word_symbols, freq in word_freqs.items():
                for i in range(len(word_symbols) - 1):
                    pair_counts[(word_symbols[i], word_symbols[i + 1])] += freq

            if not pair_counts:
                break

            best_pair, best_freq = max(pair_counts.items(), key=lambda x: x[1])
            if best_freq < self.min_pair_frequency:
                break

            merged_token = best_pair[0] + best_pair[1]
            if merged_token not in vocab:
                vocab[merged_token] = len(vocab)
            merges.append(best_pair)

            # Apply merge across word_freqs table
            updated_word_freqs: Counter[Tuple[str, ...]] = Counter()
            p0, p1 = best_pair
            for word_symbols, freq in word_freqs.items():
                new_symbols: List[str] = []
                idx = 0
                n = len(word_symbols)
                while idx < n:
                    if idx < n - 1 and word_symbols[idx] == p0 and word_symbols[idx + 1] == p1:
                        new_symbols.append(merged_token)
                        idx += 2
                    else:
                        new_symbols.append(word_symbols[idx])
                        idx += 1
                updated_word_freqs[tuple(new_symbols)] += freq
            word_freqs = updated_word_freqs

        id_to_token = {idx: tok for tok, idx in vocab.items()}
        self.artifact = TrainedBPEArtifact(
            vocab=vocab,
            id_to_token=id_to_token,
            merges=merges,
            special_tokens=special_map,
        )

        elapsed_ms = round((time.perf_counter() - start_t) * 1000, 2)
        self.artifact.metrics = self.evaluate_compression(corpus, elapsed_ms)
        return self.artifact

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> List[int]:
        if self.artifact is None:
            raise RuntimeError("Tokenizer must be trained or loaded before encoding.")

        vocab = self.artifact.vocab
        special_map = self.artifact.special_tokens
        token_ids: List[int] = []

        if add_bos and "<|begin_of_text|>" in special_map:
            token_ids.append(special_map["<|begin_of_text|>"])

        # Handle special tokens verbatim if present in input string
        remaining = text
        for sp_str, sp_id in sorted(special_map.items(), key=lambda x: len(x[0]), reverse=True):
            if sp_str in remaining:
                parts = remaining.split(sp_str)
                encoded_parts: List[int] = []
                for idx, part in enumerate(parts):
                    if part:
                        encoded_parts.extend(self._encode_plain_segment(part))
                    if idx < len(parts) - 1:
                        encoded_parts.append(sp_id)
                if add_eos and "<|end_of_text|>" in special_map:
                    encoded_parts.append(special_map["<|end_of_text|>"])
                return token_ids + encoded_parts

        token_ids.extend(self._encode_plain_segment(remaining))
        if add_eos and "<|end_of_text|>" in special_map:
            token_ids.append(special_map["<|end_of_text|>"])
        return token_ids

    def _encode_plain_segment(self, segment: str) -> List[int]:
        assert self.artifact is not None
        vocab = self.artifact.vocab
        merge_ranks = {pair: rank for rank, pair in enumerate(self.artifact.merges)}
        ids: List[int] = []

        for match in self.PRETOKENIZE_REGEX.finditer(segment):
            piece = match.group(0)
            symbols = [f"<0x{b:02X}>" for b in piece.encode("utf-8")]

            while len(symbols) > 1:
                candidates = [
                    (merge_ranks.get((symbols[i], symbols[i + 1]), 10**9), i)
                    for i in range(len(symbols) - 1)
                ]
                best_rank, best_idx = min(candidates, key=lambda x: x[0])
                if best_rank >= 10**9:
                    break
                p0, p1 = symbols[best_idx], symbols[best_idx + 1]
                merged = p0 + p1
                symbols = symbols[:best_idx] + [merged] + symbols[best_idx + 2 :]

            for sym in symbols:
                ids.append(vocab[sym])

        return ids

    def decode(self, token_ids: List[int], skip_special_tokens: bool = True) -> str:
        if self.artifact is None:
            raise RuntimeError("Tokenizer must be trained or loaded before decoding.")

        id_to_tok = self.artifact.id_to_token
        special_ids = set(self.artifact.special_tokens.values())
        hex_byte_pattern = re.compile(r"<0x([0-9A-Fa-f]{2})>")

        raw_bytes = bytearray()
        output_chunks: List[str] = []

        for tid in token_ids:
            if tid in special_ids:
                if raw_bytes:
                    output_chunks.append(raw_bytes.decode("utf-8", errors="replace"))
                    raw_bytes.clear()
                if not skip_special_tokens:
                    output_chunks.append(id_to_tok.get(tid, ""))
                continue

            tok_str = id_to_tok.get(tid, "")
            for hex_match in hex_byte_pattern.finditer(tok_str):
                raw_bytes.append(int(hex_match.group(1), 16))

        if raw_bytes:
            output_chunks.append(raw_bytes.decode("utf-8", errors="replace"))

        return "".join(output_chunks)

    def evaluate_compression(self, sample_texts: List[str], elapsed_ms: float = 0.0) -> TokenizerMetrics:
        assert self.artifact is not None
        total_chars = sum(len(t) for t in sample_texts)
        total_bytes = sum(len(t.encode("utf-8")) for t in sample_texts)
        total_words = sum(len(t.split()) for t in sample_texts)
        total_tokens = sum(len(self.encode(t)) for t in sample_texts) or 1

        return TokenizerMetrics(
            vocab_size=len(self.artifact.vocab),
            num_merges=len(self.artifact.merges),
            chars_per_token=round(total_chars / float(total_tokens), 4),
            bytes_per_token=round(total_bytes / float(total_tokens), 4),
            fertility_tokens_per_word=round(total_tokens / float(max(1, total_words)), 4),
            unk_rate=0.0,
            training_time_ms=elapsed_ms,
        )

    def save_tokenizer(self, output_path: str | Path) -> None:
        if self.artifact is None:
            raise RuntimeError("No trained tokenizer artifact to save.")
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "vocab": self.artifact.vocab,
            "merges": [list(p) for p in self.artifact.merges],
            "special_tokens": self.artifact.special_tokens,
            "metrics": self.artifact.metrics.__dict__,
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
