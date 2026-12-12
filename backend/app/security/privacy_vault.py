from __future__ import annotations

from dataclasses import dataclass, field
import re
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

# Dihedral group D5 tables for exact Verhoeff checksum validation
_VERHOEFF_D = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6),
    (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8),
    (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2),
    (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4),
    (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)

_VERHOEFF_P = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2),
    (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0),
    (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5),
    (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)

_VERHOEFF_INV = (0, 4, 3, 2, 1, 5, 6, 7, 8, 9)

VAULT_TOKEN_PREFIX = "[[LUMO_VAULT:"
VAULT_TOKEN_RE = re.compile(r"\[\[LUMO_VAULT:([A-Z_]+):(\d+)\]\]")

# High-precision compiled patterns (ordered from most specific to broadest)
_RE_GOV_ID_12 = re.compile(r"(?<!\d)([2-9]\d{3}[\s-]?\d{4}[\s-]?\d{4})(?!\d)")
_RE_PAN = re.compile(r"(?<![A-Za-z0-9])([A-Z]{5}[0-9]{4}[A-Z])(?![A-Za-z0-9])")
_RE_CARD = re.compile(r"(?<!\d)((?:\d[ -]?){13,19})(?!\d)")
_RE_EMAIL = re.compile(
    r"(?<![A-Za-z0-9._%+-])([A-Za-z0-9._%+-]{1,64}@[A-Za-z0-9.-]{1,253}\.[A-Za-z]{2,16})(?![A-Za-z0-9._%+-])"
)
_RE_IN_PHONE = re.compile(
    r"(?<!\d)((?:\+91[\s-]?|91[\s-]?|0)?[6-9]\d{4}[\s-]?\d{5})(?!\d)"
)
_RE_SECRET_TOKEN = re.compile(
    r"(?<![A-Za-z0-9_-])((?:sk-[A-Za-z0-9]{20,}|nvapi-[A-Za-z0-9_-]{20,}|cfut_[A-Za-z0-9_-]{20,}|AIza[0-9A-Za-z_-]{30,}|ghp_[A-Za-z0-9]{30,}))(?![A-Za-z0-9_-])"
)


def verhoeff_validate(digits: str) -> bool:
    """Validate 12-digit Indian UID checksum using Verhoeff dihedral group D5."""
    clean = re.sub(r"\D", "", digits)
    if len(clean) != 12 or clean[0] in ("0", "1"):
        return False
    c = 0
    for idx, ch in enumerate(reversed(clean)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[idx % 8][int(ch)]]
    return c == 0


def compute_verhoeff_check_digit(partial_digits: str) -> str:
    """Compute valid Verhoeff check digit for unit-test generation without hardcoded IDs."""
    c = 0
    for idx, ch in enumerate(reversed(partial_digits)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[(idx + 1) % 8][int(ch)]]
    return str(_VERHOEFF_INV[c])


def luhn_validate(digits: str) -> bool:
    """Validate payment card numbers via Luhn mod-10 to prevent order-ID false positives."""
    clean = re.sub(r"\D", "", digits)
    if not (13 <= len(clean) <= 19):
        return False
    total = 0
    parity = len(clean) % 2
    for idx, ch in enumerate(clean):
        d = int(ch)
        if idx % 2 == parity:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


@dataclass
class EphemeralVaultSession:
    """
    Request-scoped privacy vault.
    NEVER persisted to Postgres, pgvector, or logs. Destroyed after stream completion.
    """

    created_at: float = field(default_factory=time.perf_counter)
    _token_to_raw: Dict[str, str] = field(default_factory=dict)
    _raw_to_token: Dict[str, str] = field(default_factory=dict)
    _category_counts: Dict[str, int] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def _register(self, category: str, raw_value: str) -> str:
        with self._lock:
            existing = self._raw_to_token.get(raw_value)
            if existing:
                return existing
            idx = self._category_counts.get(category, 0) + 1
            self._category_counts[category] = idx
            token = f"[[LUMO_VAULT:{category}:{idx}]]"
            self._token_to_raw[token] = raw_value
            self._raw_to_token[raw_value] = token
            return token

    def redact_text(self, text: str) -> str:
        """Mask sensitive Indian PII & secrets before any prompt leaves the backend."""
        if not text or len(text) < 6:
            return text

        out = text

        # 1. API keys & bearer secrets
        out = _RE_SECRET_TOKEN.sub(lambda m: self._register("SECRET", m.group(1)), out)

        # 2. 12-digit Verhoeff-validated UID (Aadhaar)
        def _sub_uid(match: re.Match[str]) -> str:
            val = match.group(1)
            return self._register("GOV_ID", val) if verhoeff_validate(val) else val

        out = _RE_GOV_ID_12.sub(_sub_uid, out)

        # 3. Payment cards (Luhn-validated 13-19 digits)
        def _sub_card(match: re.Match[str]) -> str:
            val = match.group(1)
            return self._register("CARD", val) if luhn_validate(val) else val

        out = _RE_CARD.sub(_sub_card, out)

        # 4. Indian PAN
        out = _RE_PAN.sub(lambda m: self._register("PAN", m.group(1)), out)

        # 5. Email addresses
        out = _RE_EMAIL.sub(lambda m: self._register("EMAIL", m.group(1)), out)

        # 6. Indian mobile numbers
        def _sub_phone(match: re.Match[str]) -> str:
            val = match.group(1)
            digits = re.sub(r"\D", "", val)
            if len(digits) == 10 or (len(digits) == 12 and digits.startswith("91")) or (len(digits) == 11 and digits.startswith("0")):
                return self._register("PHONE", val)
            return val

        out = _RE_IN_PHONE.sub(_sub_phone, out)
        return out

    def redact_messages(self, messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Return a deep-safe redacted copy of chat history before upstream LLM calls."""
        redacted: List[Dict[str, Any]] = []
        for msg in messages:
            copy_msg = dict(msg)
            content = copy_msg.get("content")
            if isinstance(content, str):
                copy_msg["content"] = self.redact_text(content)
            elif isinstance(content, list):
                new_parts = []
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str):
                        p_copy = dict(part)
                        p_copy["text"] = self.redact_text(p_copy["text"])
                        new_parts.append(p_copy)
                    else:
                        new_parts.append(part)
                copy_msg["content"] = new_parts
            redacted.append(copy_msg)
        return redacted

    def restore_text(self, text: str) -> str:
        """Restore placeholders only in the user's own final response stream."""
        if not text or not self._token_to_raw or VAULT_TOKEN_PREFIX not in text:
            return text
        with self._lock:
            return VAULT_TOKEN_RE.sub(lambda m: self._token_to_raw.get(m.group(0), m.group(0)), text)

    @property
    def total_redacted(self) -> int:
        with self._lock:
            return len(self._token_to_raw)

    def get_public_summary(self) -> Dict[str, Any]:
        """Safe metadata for SSE `pipeline_firewall` and UI Privacy Lock badge (zero raw PII)."""
        with self._lock:
            labels = {
                "GOV_ID": "Government ID",
                "PAN": "PAN",
                "PHONE": "Phone number",
                "EMAIL": "Email address",
                "CARD": "Card number",
                "SECRET": "API secret",
            }
            categories = [
                {"code": code, "label": labels.get(code, code), "count": count}
                for code, count in self._category_counts.items()
            ]
            return {
                "redacted_count": len(self._token_to_raw),
                "categories": categories,
                "vault_ephemeral": True,
                "latency_ms": round((time.perf_counter() - self.created_at) * 1000.0, 2),
            }

    def wipe(self) -> None:
        """Explicitly clear sensitive mappings once the turn completes."""
        with self._lock:
            self._token_to_raw.clear()
            self._raw_to_token.clear()


class StreamingVaultRestorer:
    """
    Chunk-boundary-safe SSE detokenizer.
    Handles split vault tokens like `[[LUMO_VAU` + `LT:PAN:1]]` without leaking placeholder text.
    """

    def __init__(self, vault: EphemeralVaultSession) -> None:
        self._vault = vault
        self._pending = ""

    def feed(self, delta: str) -> str:
        if not delta:
            return ""
        if self._vault.total_redacted == 0:
            return delta

        buf = self._pending + delta
        self._pending = ""

        # Replace any fully formed tokens first
        buf = self._vault.restore_text(buf)

        # Hold back trailing partial delimiter if it could become [[LUMO_VAULT:...]]
        open_idx = buf.rfind("[[")
        if open_idx != -1:
            tail = buf[open_idx:]
            if "]]" not in tail and len(tail) <= 40:
                if VAULT_TOKEN_PREFIX.startswith(tail) or tail.startswith(VAULT_TOKEN_PREFIX):
                    self._pending = tail
                    return buf[:open_idx]
        elif buf.endswith("["):
            self._pending = "["
            return buf[:-1]

        return buf

    def flush(self) -> str:
        if not self._pending:
            return ""
        rest = self._vault.restore_text(self._pending)
        self._pending = ""
        return rest
