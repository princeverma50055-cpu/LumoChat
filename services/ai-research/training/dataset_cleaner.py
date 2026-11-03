from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Counter as CounterType, Dict, List, Optional, Tuple
from collections import Counter


@dataclass
class CleaningAuditStats:
    total_input_docs: int = 0
    accepted_docs: int = 0
    rejected_too_short: int = 0
    rejected_low_alpha_ratio: int = 0
    rejected_high_symbol_ratio: int = 0
    rejected_repetitive_ngrams: int = 0
    pii_redactions_applied: int = 0
    acceptance_rate: float = 0.0


@dataclass
class CleanedDocument:
    doc_id: str
    clean_text: str
    word_count: int
    alpha_ratio: float
    symbol_to_word_ratio: float
    top_3gram_repetition_ratio: float
    quality_score: float
    pii_redacted: bool = False


class DatasetQualityCleaner:
    """
    Multi-stage heuristic quality filter based on DeepMind Gopher & HuggingFace FineWeb standards.
    """

    HTML_TAG_RE = re.compile(r"<[^>]+>")
    PII_PATTERNS: List[Tuple[re.Pattern[str], str]] = [
        (re.compile(r"\b(?:lumo_sk_[a-fA-F0-9]{16,64}|sk-[a-zA-Z0-9]{20,64})\b"), "<|REDACTED_KEY|>"),
        (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,7}\b"), "<|REDACTED_EMAIL|>"),
        (re.compile(r"\b(?:\+91[\-\s]?)?[6-9]\d{9}\b"), "<|REDACTED_PHONE|>"),
    ]

    def __init__(
        self,
        min_words: int = 8,
        min_alpha_token_ratio: float = 0.55,
        max_symbol_to_word_ratio: float = 0.35,
        max_3gram_repetition: float = 0.30,
    ) -> None:
        self.min_words = min_words
        self.min_alpha_token_ratio = min_alpha_token_ratio
        self.max_symbol_to_word_ratio = max_symbol_to_word_ratio
        self.max_3gram_repetition = max_3gram_repetition

    def clean_and_filter_batch(
        self, raw_documents: List[Dict[str, str]]
    ) -> Tuple[List[CleanedDocument], CleaningAuditStats]:
        stats = CleaningAuditStats(total_input_docs=len(raw_documents))
        accepted: List[CleanedDocument] = []

        for idx, item in enumerate(raw_documents):
            doc_id = item.get("id") or f"doc_{idx}"
            raw_text = item.get("text", "")
            doc_result, rejection_reason = self.clean_single_document(doc_id, raw_text)

            if rejection_reason == "too_short":
                stats.rejected_too_short += 1
            elif rejection_reason == "low_alpha_ratio":
                stats.rejected_low_alpha_ratio += 1
            elif rejection_reason == "high_symbol_ratio":
                stats.rejected_high_symbol_ratio += 1
            elif rejection_reason == "repetitive_ngrams":
                stats.rejected_repetitive_ngrams += 1
            elif doc_result is not None:
                if doc_result.pii_redacted:
                    stats.pii_redactions_applied += 1
                accepted.append(doc_result)
                stats.accepted_docs += 1

        stats.acceptance_rate = round(
            stats.accepted_docs / float(max(1, stats.total_input_docs)), 4
        )
        return accepted, stats

    def clean_single_document(
        self, doc_id: str, raw_text: str
    ) -> Tuple[Optional[CleanedDocument], Optional[str]]:
        # 1. Unicode NFKC normalization & HTML tag stripping
        text = unicodedata.normalize("NFKC", raw_text)
        text = self.HTML_TAG_RE.sub(" ", text)

        # 2. Redact PII / Secret keys
        pii_redacted = False
        for pattern, token in self.PII_PATTERNS:
            if pattern.search(text):
                text = pattern.sub(token, text)
                pii_redacted = True

        # Normalize excessive whitespace while preserving code/paragraph newlines
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text).strip()

        words = text.split()
        word_count = len(words)
        if word_count < self.min_words:
            return None, "too_short"

        # 3. Gopher Rule: Fraction of words containing at least one alphabetic character
        alpha_words = sum(1 for w in words if any(ch.isalpha() for ch in w))
        alpha_ratio = round(alpha_words / float(word_count), 4)
        if alpha_ratio < self.min_alpha_token_ratio:
            return None, "low_alpha_ratio"

        # 4. Symbol-to-word ratio (#, ellipsis, broken scraping artifacts)
        symbol_count = text.count("#") + text.count("...") + text.count("\ufffd")
        symbol_ratio = round(symbol_count / float(word_count), 4)
        if symbol_ratio > self.max_symbol_to_word_ratio:
            return None, "high_symbol_ratio"

        # 5. Top 3-gram repetition ratio (detects degenerate scraper loops)
        rep_ratio = self._compute_3gram_repetition(words)
        if rep_ratio > self.max_3gram_repetition:
            return None, "repetitive_ngrams"

        quality_score = round(
            min(
                1.0,
                0.45 * alpha_ratio
                + 0.35 * (1.0 - rep_ratio)
                + 0.20 * min(1.0, word_count / 250.0),
            ),
            4,
        )

        return (
            CleanedDocument(
                doc_id=doc_id,
                clean_text=text,
                word_count=word_count,
                alpha_ratio=alpha_ratio,
                symbol_to_word_ratio=symbol_ratio,
                top_3gram_repetition_ratio=rep_ratio,
                quality_score=quality_score,
                pii_redacted=pii_redacted,
            ),
            None,
        )

    @staticmethod
    def _compute_3gram_repetition(words: List[str]) -> float:
        if len(words) < 6:
            return 0.0
        lowered = [w.lower() for w in words]
        trigrams = [tuple(lowered[i : i + 3]) for i in range(len(lowered) - 2)]
        counts: CounterType[Tuple[str, ...]] = Counter(trigrams)
        most_common_freq = counts.most_common(1)[0][1]
        if most_common_freq <= 1:
            return 0.0
        return round((most_common_freq * 3) / float(len(words)), 4)
