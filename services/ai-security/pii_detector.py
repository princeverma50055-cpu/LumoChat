from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Tuple


@dataclass
class PIIMatchEntity:
    pii_type: str
    raw_value: str
    masked_value: str
    span: Tuple[int, int]
    checksum_verified: bool
    confidence: float


@dataclass
class PIIScanReport:
    contains_pii: bool
    total_matches: int
    redacted_text: str
    entities: List[PIIMatchEntity] = field(default_factory=list)
    counts_by_type: Dict[str, int] = field(default_factory=dict)


class PIIDetectorEngine:
    """
    Precision PII detector combining regex extraction with Luhn (credit card)
    and Verhoeff D5 dihedral group (Aadhaar) mathematical checksum verification.
    """

    # Verhoeff D5 multiplication, permutation, and inverse tables for 12-digit Aadhaar validation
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

    PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
        ("INDIA_PAN", re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b")),
        ("INDIA_GSTIN", re.compile(r"\b[0-3][0-9][A-Z]{5}[0-9]{4}[A-Z][1-9A-Z]Z[0-9A-Z]\b")),
        ("INDIA_IFSC", re.compile(r"\b[A-Z]{4}0[A-Z0-9]{6}\b")),
        ("EMAIL_ADDRESS", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,7}\b")),
        ("INDIA_MOBILE", re.compile(r"(?:\+91[\-\s]?)?[6-9]\d{9}\b")),
        ("PAYMENT_CARD", re.compile(r"\b(?:\d[ -]*?){13,19}\b")),
        ("INDIA_AADHAAR", re.compile(r"\b[2-9]\d{3}[\s\-]?\d{4}[\s\-]?\d{4}\b")),
    ]

    def scan_and_redact(self, text: str) -> PIIScanReport:
        if not text:
            return PIIScanReport(contains_pii=False, total_matches=0, redacted_text="")

        entities: List[PIIMatchEntity] = []
        counts: Dict[str, int] = {}

        for pii_type, pattern in self.PATTERNS:
            for match in pattern.finditer(text):
                raw_val = match.group(0)
                span = match.span()

                if pii_type == "PAYMENT_CARD":
                    digits = re.sub(r"\D", "", raw_val)
                    if len(digits) < 13 or len(digits) > 19 or not self.verify_luhn_checksum(digits):
                        continue
                    masked = f"<|PII:CARD_ENDING_{digits[-4:]}|>"
                    verified = True
                    conf = 0.99

                elif pii_type == "INDIA_AADHAAR":
                    digits = re.sub(r"\D", "", raw_val)
                    if len(digits) != 12:
                        continue
                    verified = self.verify_verhoeff_checksum(digits)
                    conf = 0.99 if verified else 0.78
                    masked = f"<|PII:AADHAAR_XXXX_{digits[-4:]}|>"

                else:
                    verified = True
                    conf = 0.96
                    masked = f"<|PII:{pii_type}|>"

                entities.append(
                    PIIMatchEntity(
                        pii_type=pii_type,
                        raw_value=raw_val,
                        masked_value=masked,
                        span=span,
                        checksum_verified=verified,
                        confidence=conf,
                    )
                )
                counts[pii_type] = counts.get(pii_type, 0) + 1

        # Deduplicate overlapping spans (prefer earlier/longer match) and replace right-to-left
        entities.sort(key=lambda e: (e.span[0], -(e.span[1] - e.span[0])))
        non_overlapping: List[PIIMatchEntity] = []
        last_end = -1
        for ent in entities:
            if ent.span[0] >= last_end:
                non_overlapping.append(ent)
                last_end = ent.span[1]

        redacted = text
        for ent in reversed(non_overlapping):
            s, e = ent.span
            redacted = redacted[:s] + ent.masked_value + redacted[e:]

        return PIIScanReport(
            contains_pii=len(non_overlapping) > 0,
            total_matches=len(non_overlapping),
            redacted_text=redacted,
            entities=non_overlapping,
            counts_by_type=counts,
        )

    @staticmethod
    def verify_luhn_checksum(digits: str) -> bool:
        """Validates 13-19 digit payment card numbers via the Luhn Mod-10 algorithm."""
        if not digits.isdigit() or len(set(digits)) == 1:
            return False
        total = 0
        reverse_digits = [int(d) for d in reversed(digits)]
        for idx, d in enumerate(reverse_digits):
            if idx % 2 == 1:
                doubled = d * 2
                total += (doubled - 9) if doubled > 9 else doubled
            else:
                total += d
        return (total % 10) == 0

    @classmethod
    def verify_verhoeff_checksum(cls, digits: str) -> bool:
        """Validates 12-digit Indian Aadhaar numbers via the Verhoeff D5 dihedral group checksum."""
        if not digits.isdigit() or len(digits) != 12:
            return False
        c = 0
        for idx, ch in enumerate(reversed(digits)):
            p_val = cls._VERHOEFF_P[idx % 8][int(ch)]
            c = cls._VERHOEFF_D[c][p_val]
        return c == 0
