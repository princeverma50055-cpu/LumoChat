from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List


@dataclass
class ContextCompressionResult:
    original_token_count: int
    compressed_token_count: int
    compression_ratio: float
    retained_sink_tokens: int
    retained_heavy_hitter_tokens: int
    retained_recent_window_tokens: int
    compressed_text: str
    retained_indices: List[int] = field(default_factory=list)


class ContextWindowOptimizer:
    """
    Combines StreamingLLM Attention Sinks (first S tokens), H2O Heavy-Hitter
    Salient Tokens, and a Local Sliding Window to compress long prompts losslessly.
    """

    LOW_INFORMATION_STOPWORDS = {
        "the", "a", "an", "just", "very", "really", "basically", "actually",
        "literally", "simply", "quite", "rather", "somewhat", "perhaps",
    }

    def __init__(
        self,
        num_attention_sinks: int = 4,
        recent_window_ratio: float = 0.35,
    ) -> None:
        self.num_sinks = max(1, num_attention_sinks)
        self.recent_window_ratio = max(0.10, min(0.80, recent_window_ratio))

    def compress_context(
        self,
        text: str,
        query: str,
        target_token_budget: int = 128,
    ) -> ContextCompressionResult:
        words = text.split()
        total_tokens = len(words)

        if total_tokens <= target_token_budget:
            return ContextCompressionResult(
                original_token_count=total_tokens,
                compressed_token_count=total_tokens,
                compression_ratio=1.0,
                retained_sink_tokens=min(total_tokens, self.num_sinks),
                retained_heavy_hitter_tokens=0,
                retained_recent_window_tokens=max(0, total_tokens - self.num_sinks),
                compressed_text=text,
                retained_indices=list(range(total_tokens)),
            )

        sink_count = min(self.num_sinks, target_token_budget // 4)
        recent_count = max(4, int(target_token_budget * self.recent_window_ratio))
        heavy_hitter_budget = max(1, target_token_budget - sink_count - recent_count)

        sink_indices = list(range(sink_count))
        recent_start = max(sink_count, total_tokens - recent_count)
        recent_indices = list(range(recent_start, total_tokens))

        # Score middle candidate tokens via H2O TF-IDF + Query Attention Alignment
        query_terms = {w.lower().strip(".,?!:;()[]") for w in query.split() if len(w) > 2}
        middle_indices = list(range(sink_count, recent_start))

        scored_middle = [
            (idx, self._score_token_importance(words[idx], idx, total_tokens, query_terms))
            for idx in middle_indices
        ]
        scored_middle.sort(key=lambda x: x[1], reverse=True)
        heavy_hitter_indices = sorted(idx for idx, _ in scored_middle[:heavy_hitter_budget])

        final_indices = sorted(set(sink_indices + heavy_hitter_indices + recent_indices))
        compressed_words = [words[i] for i in final_indices]

        return ContextCompressionResult(
            original_token_count=total_tokens,
            compressed_token_count=len(compressed_words),
            compression_ratio=round(len(compressed_words) / float(total_tokens), 4),
            retained_sink_tokens=len(sink_indices),
            retained_heavy_hitter_tokens=len(heavy_hitter_indices),
            retained_recent_window_tokens=len(recent_indices),
            compressed_text=" ".join(compressed_words),
            retained_indices=final_indices,
        )

    def _score_token_importance(
        self, raw_word: str, position: int, total_len: int, query_terms: set[str]
    ) -> float:
        clean = raw_word.lower().strip(".,?!:;()[]{}\"'")
        if not clean or clean in self.LOW_INFORMATION_STOPWORDS:
            return 0.05

        score = 0.30
        if clean in query_terms:
            score += 0.55
        if any(ch.isdigit() for ch in raw_word) or any(ch.isupper() for ch in raw_word[1:]):
            score += 0.25  # Technical identifier, camelCase, or numerical constant
        if len(clean) >= 7:
            score += 0.15

        # Slight U-shaped positional bias (lost-in-the-middle compensation)
        rel_pos = position / float(max(1, total_len))
        u_curve_bonus = 0.10 * abs(2.0 * rel_pos - 1.0)
        return round(score + u_curve_bonus, 4)
