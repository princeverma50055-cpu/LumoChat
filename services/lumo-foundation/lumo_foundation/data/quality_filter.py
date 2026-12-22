"""Category-aware quality scoring that preserves code, math, and multilingual text."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

from lumo_foundation.data.clean import CleanedDocument

TECHNICAL_CATEGORIES = {
    "programming",
    "software_engineering",
    "mathematics",
    "technical_docs",
    "science",
}

_WORD_RE = re.compile(r"[\w\u0900-\u0D7F]+", re.UNICODE)


@dataclass
class QualityConfig:
    """Configurable document quality thresholds."""

    min_words: int = 5
    min_quality_score: float = 0.45
    max_line_repetition_ratio: float = 0.45
    max_char_repetition_run: int = 14
    min_alnum_ratio_prose: float = 0.50
    min_alnum_ratio_technical: float = 0.25


@dataclass(frozen=True)
class QualityAssessment:
    passed: bool
    score: float
    reason: str | None
    word_count: int
    alnum_ratio: float
    unique_word_ratio: float
    line_repetition_ratio: float


def _max_repeated_char_run(text: str) -> int:
    best = 0
    current = 0
    prev = ""
    for ch in text:
        if ch == prev and not ch.isspace():
            current += 1
        else:
            prev = ch
            current = 1
        if current > best:
            best = current
    return best


def assess_quality(
    doc: CleanedDocument,
    config: QualityConfig | None = None,
) -> QualityAssessment:
    """Compute a transparent [0.0, 1.0] quality score without harming code or math."""
    cfg = config or QualityConfig()
    text = doc.text
    is_technical = doc.category in TECHNICAL_CATEGORIES or doc.detected_language == "code"

    words = _WORD_RE.findall(text)
    word_count = len(words)
    if word_count < cfg.min_words:
        return QualityAssessment(
            passed=False,
            score=0.0,
            reason="too_few_words",
            word_count=word_count,
            alnum_ratio=0.0,
            unique_word_ratio=0.0,
            line_repetition_ratio=0.0,
        )

    non_ws = [ch for ch in text if not ch.isspace()]
    alnum_count = sum(1 for ch in non_ws if ch.isalnum() or (0x0900 <= ord(ch) <= 0x0D7F))
    alnum_ratio = alnum_count / max(1, len(non_ws))

    min_alnum = cfg.min_alnum_ratio_technical if is_technical else cfg.min_alnum_ratio_prose
    if alnum_ratio < min_alnum:
        return QualityAssessment(
            passed=False,
            score=round(alnum_ratio, 4),
            reason="low_alphanumeric_ratio",
            word_count=word_count,
            alnum_ratio=round(alnum_ratio, 4),
            unique_word_ratio=0.0,
            line_repetition_ratio=0.0,
        )

    # Check degenerate repeated character spam (e.g. "aaaaaaaaaaaaaaa")
    if not is_technical and _max_repeated_char_run(text) > cfg.max_char_repetition_run:
        return QualityAssessment(
            passed=False,
            score=0.1,
            reason="repeated_character_noise",
            word_count=word_count,
            alnum_ratio=round(alnum_ratio, 4),
            unique_word_ratio=0.0,
            line_repetition_ratio=0.0,
        )

    # Line repetition ratio (duplicate non-trivial lines)
    non_empty_lines = [ln.strip() for ln in text.splitlines() if len(ln.strip()) >= 12]
    if len(non_empty_lines) >= 4:
        line_counts = Counter(non_empty_lines)
        repeated = sum(c - 1 for c in line_counts.values() if c > 1)
        line_rep_ratio = repeated / len(non_empty_lines)
    else:
        line_rep_ratio = 0.0

    if line_rep_ratio > cfg.max_line_repetition_ratio:
        return QualityAssessment(
            passed=False,
            score=round(max(0.0, 1.0 - line_rep_ratio), 4),
            reason="excessive_line_repetition",
            word_count=word_count,
            alnum_ratio=round(alnum_ratio, 4),
            unique_word_ratio=0.0,
            line_repetition_ratio=round(line_rep_ratio, 4),
        )

    # Lexical diversity (scaled smoothly for longer docs)
    lower_words = [w.lower() for w in words]
    unique_ratio = len(set(lower_words)) / word_count
    diversity_score = min(1.0, unique_ratio * (1.8 if word_count > 120 else 1.25))

    # Length bonus (rewards substantive documents without rejecting valid short lessons)
    length_score = min(1.0, word_count / 40.0)
    structure_score = min(1.0, alnum_ratio / (0.65 if is_technical else 0.80))
    rep_penalty = 1.0 - min(1.0, line_rep_ratio * 1.5)

    final_score = round(
        0.35 * diversity_score + 0.25 * structure_score + 0.20 * length_score + 0.20 * rep_penalty,
        4,
    )
    passed = final_score >= cfg.min_quality_score
    return QualityAssessment(
        passed=passed,
        score=final_score,
        reason=None if passed else "below_quality_threshold",
        word_count=word_count,
        alnum_ratio=round(alnum_ratio, 4),
        unique_word_ratio=round(unique_ratio, 4),
        line_repetition_ratio=round(line_rep_ratio, 4),
    )
