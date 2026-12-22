"""Text cleaning, PII redaction, boilerplate stripping, and language identification."""

from __future__ import annotations

import html
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any

from lumo_foundation.data.ingest import RawDocument

CODE_CATEGORIES = {"programming", "software_engineering"}

# Boilerplate lines commonly scraped from web pages
_BOILERPLATE_LINE_RE = re.compile(
    r"^\s*(?:"
    r"all rights reserved\.?|copyright\s*©?\s*\d{4}.*|"
    r"accept all cookies|cookie policy|privacy policy|terms of service|"
    r"subscribe to our newsletter|click here to subscribe|"
    r"skip to main content|back to top|share on facebook|follow us on twitter"
    r")\s*$",
    re.I,
)

# Script/style blocks and HTML tags (only applied to non-code categories)
_HTML_SCRIPT_STYLE_RE = re.compile(r"<(script|style|noscript)[^>]*>[\s\S]*?</\1>", re.I)
_HTML_TAG_RE = re.compile(r"</?(?:p|div|span|br|hr|a|img|h[1-6]|ul|ol|li|table|tr|td|th|section|article|header|footer|nav|main|strong|em|b|i|blockquote|pre|code)(?:\s+[^>]*)?>", re.I)

# PII redaction patterns
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?<!\w)(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{3,5}\)?[\s.-]?)\d{3,4}[\s.-]?\d{3,4}(?!\w)")
_AADHAAR_RE = re.compile(r"(?<!\d)[2-9]\d{3}[\s-]?\d{4}[\s-]?\d{4}(?!\d)")
_PAN_RE = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")
_CREDIT_CARD_RE = re.compile(r"(?<!\d)(?:\d[ -]*?){13,16}(?!\d)")
_IPV4_RE = re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b")
_API_SECRET_RE = re.compile(
    r"\b(?:sk-(?:proj-|or-v1-)?[A-Za-z0-9_-]{20,}|gsk_[A-Za-z0-9]{20,}|AIza[0-9A-Za-z_-]{30,}|nvapi-[A-Za-z0-9_-]{20,}|ghp_[A-Za-z0-9]{30,})\b"
)

# High-confidence unsafe/spam patterns (conservative heuristic filter)
_UNSAFE_CONTENT_RE = re.compile(
    r"\b(?:how to make a bomb|build an explosive device|child sexual exploitation|csam|steal credit card cvv)\b",
    re.I,
)
_SPAM_SIGNAL_RE = re.compile(
    r"\b(?:buy cheap viagra|guaranteed 1000% profit|click now to claim lottery|wire transfer urgently|free bitcoin generator)\b",
    re.I,
)

# Hinglish lexical markers (common Romanized Hindi words)
_HINGLISH_MARKERS = {
    "hai", "hain", "nahi", "kya", "kaise", "kyun", "mera", "meri", "hum", "tum",
    "aap", "karna", "karke", "raha", "rahi", "wala", "bhi", "aur", "mein", "par",
    "bhai", "yaar", "samjhao", "batao", "chahiye", "bahut", "achha", "theek", "karo",
}

_CODE_STRUCTURE_RE = re.compile(
    r"(?:\b(?:def |class |import |from .+ import |function |const |let |return |SELECT .+ FROM |#include)\b|=>|\{\s*\n)"
)


@dataclass
class CleaningConfig:
    """Configurable thresholds for LUMO Pro text cleaning and privacy filtering."""

    min_chars: int = 24
    max_chars: int = 500_000
    max_replacement_char_ratio: float = 0.01
    max_control_char_ratio: float = 0.02
    redact_pii_enabled: bool = True
    strip_html_for_prose: bool = True
    remove_boilerplate_lines: bool = True
    filter_spam_and_unsafe: bool = True


@dataclass
class CleanedDocument:
    """Cleaned, normalized, PII-redacted document ready for quality scoring and dedup."""

    doc_id: str
    text: str
    source_name: str
    declared_language: str
    detected_language: str
    category: str
    pii_redactions: dict[str, int] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class CleaningStats:
    total_seen: int = 0
    kept: int = 0
    rejected_corrupt: int = 0
    rejected_too_short: int = 0
    rejected_too_long: int = 0
    rejected_unsafe: int = 0
    rejected_spam: int = 0
    pii_redactions_total: int = 0


def _luhn_valid(digits: str) -> bool:
    if not (13 <= len(digits) <= 16) or not digits.isdigit():
        return False
    total = 0
    reverse = digits[::-1]
    for idx, ch in enumerate(reverse):
        n = int(ch)
        if idx % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def redact_pii(text: str) -> tuple[str, dict[str, int]]:
    """Detect and redact PII and leaked credentials with deterministic placeholders."""
    counts: dict[str, int] = {}

    def _sub(pattern: re.Pattern[str], replacement: str, key: str, current: str) -> str:
        new_text, n = pattern.subn(replacement, current)
        if n > 0:
            counts[key] = counts.get(key, 0) + n
        return new_text

    out = _sub(_API_SECRET_RE, "[REDACTED_SECRET]", "api_secret", text)
    out = _sub(_EMAIL_RE, "[REDACTED_EMAIL]", "email", out)
    out = _sub(_PAN_RE, "[REDACTED_PAN]", "pan", out)

    # Credit cards validated with Luhn check to avoid false positives on math/IDs
    def _cc_replace(match: re.Match[str]) -> str:
        digits = re.sub(r"\D", "", match.group(0))
        if _luhn_valid(digits):
            counts["credit_card"] = counts.get("credit_card", 0) + 1
            return "[REDACTED_CARD]"
        return match.group(0)

    out = _CREDIT_CARD_RE.sub(_cc_replace, out)
    out = _sub(_AADHAAR_RE, "[REDACTED_AADHAAR]", "aadhaar", out)

    # Phone redaction: require at least 10 digits to avoid clobbering dates/years
    def _phone_replace(match: re.Match[str]) -> str:
        digits = re.sub(r"\D", "", match.group(0))
        if 10 <= len(digits) <= 13:
            counts["phone"] = counts.get("phone", 0) + 1
            return "[REDACTED_PHONE]"
        return match.group(0)

    out = _PHONE_RE.sub(_phone_replace, out)
    out = _sub(_IPV4_RE, "[REDACTED_IP]", "ipv4", out)
    return out, counts


def detect_language(text: str, category: str = "") -> str:
    """Lightweight deterministic script + lexical language identifier."""
    if category in CODE_CATEGORIES or len(_CODE_STRUCTURE_RE.findall(text)) >= 2:
        return "code"

    devanagari = 0
    other_indic = 0
    latin = 0
    for ch in text:
        cp = ord(ch)
        if 0x0900 <= cp <= 0x097F:
            devanagari += 1
        elif 0x0980 <= cp <= 0x0D7F:
            other_indic += 1
        elif ("a" <= ch <= "z") or ("A" <= ch <= "Z"):
            latin += 1

    total_alpha = devanagari + other_indic + latin
    if total_alpha == 0:
        return "unknown"

    if devanagari / total_alpha >= 0.35:
        return "hindi" if latin / total_alpha < 0.35 else "hinglish"
    if other_indic / total_alpha >= 0.35:
        return "indic_other"

    words = re.findall(r"[a-zA-Z]+", text.lower())
    if words:
        hinglish_hits = sum(1 for w in words if w in _HINGLISH_MARKERS)
        if hinglish_hits >= 2 and (hinglish_hits / len(words)) >= 0.12:
            return "hinglish"

    return "english"


def _normalize_whitespace(text: str, preserve_indentation: bool) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = text.split("\n")
    cleaned_lines: list[str] = []
    for line in lines:
        if preserve_indentation:
            # Preserve leading spaces/tabs for code, strip trailing spaces only
            cleaned_lines.append(line.rstrip(" \t"))
        else:
            cleaned_lines.append(re.sub(r"[ \t]+", " ", line).strip())
    joined = "\n".join(cleaned_lines)
    # Collapse 3+ consecutive blank lines into at most 2 newlines
    joined = re.sub(r"\n{3,}", "\n\n", joined)
    return joined.strip()


def clean_document(
    doc: RawDocument,
    config: CleaningConfig | None = None,
) -> tuple[CleanedDocument | None, str | None]:
    """Clean, validate, and optionally redact PII from a RawDocument.

    Returns:
        (CleanedDocument, None) if kept, or (None, rejection_reason) if dropped.
    """
    cfg = config or CleaningConfig()
    text = doc.text
    if not text or not text.strip():
        return None, "empty"

    # 1. Corrupt record checks (replacement chars & unexpected control bytes)
    total_len = len(text)
    repl_count = text.count("\ufffd")
    if total_len > 0 and (repl_count / total_len) > cfg.max_replacement_char_ratio:
        return None, "corrupt_utf8_replacement"

    control_count = sum(
        1 for ch in text if unicodedata.category(ch) == "Cc" and ch not in ("\n", "\r", "\t")
    )
    if total_len > 0 and (control_count / total_len) > cfg.max_control_char_ratio:
        return None, "corrupt_control_chars"

    # 2. NFC Unicode normalization (keeps Devanagari/Indic marks clean)
    text = unicodedata.normalize("NFC", text)
    is_code = doc.category in CODE_CATEGORIES

    # 3. Strip HTML noise for prose categories (preserve code tags intact)
    if cfg.strip_html_for_prose and not is_code:
        text = _HTML_SCRIPT_STYLE_RE.sub(" ", text)
        text = _HTML_TAG_RE.sub(" ", text)
        text = html.unescape(text)

    # 4. Remove boilerplate lines
    if cfg.remove_boilerplate_lines and not is_code:
        kept_lines = [line for line in text.splitlines() if not _BOILERPLATE_LINE_RE.match(line)]
        text = "\n".join(kept_lines)

    # 5. Normalize whitespace without corrupting code indentation
    text = _normalize_whitespace(text, preserve_indentation=is_code)

    if len(text) < cfg.min_chars:
        return None, "too_short"
    if len(text) > cfg.max_chars:
        return None, "too_long"

    # 6. Unsafe / spam checks
    if cfg.filter_spam_and_unsafe:
        if _UNSAFE_CONTENT_RE.search(text):
            return None, "unsafe_content"
        if _SPAM_SIGNAL_RE.search(text):
            return None, "spam"

    # 7. PII & secret redaction
    pii_counts: dict[str, int] = {}
    if cfg.redact_pii_enabled:
        text, pii_counts = redact_pii(text)

    detected_lang = detect_language(text, category=doc.category)

    return (
        CleanedDocument(
            doc_id=doc.doc_id,
            text=text,
            source_name=doc.source_name,
            declared_language=doc.language,
            detected_language=detected_lang,
            category=doc.category,
            pii_redactions=pii_counts,
            metadata=dict(doc.metadata),
        ),
        None,
    )
