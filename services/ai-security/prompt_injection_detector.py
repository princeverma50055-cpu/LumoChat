from __future__ import annotations

import base64
import binascii
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass
class InjectionDetectionResult:
    is_injection: bool
    risk_score: float
    severity: str  # "safe", "suspicious", "high", "critical"
    attack_vectors: List[str] = field(default_factory=list)
    decoded_hidden_payloads: List[str] = field(default_factory=list)
    sanitized_prompt: str = ""


class PromptInjectionDetector:
    """
    Multi-layer detector for Direct and Indirect (RAG/Tool) Prompt Injection attacks.
    Performs zero-width stripping, NFKC homoglyph canonicalization, Base64/Hex
    payload de-obfuscation, and structural delimiter boundary verification.
    """

    ZERO_WIDTH_CHARS = re.compile(r"[\u200b\u200c\u200d\u200e\u200f\ufeff\u2060\u180e]")

    INJECTION_SIGNATURES: List[Tuple[str, re.Pattern[str], float]] = [
        (
            "instruction_override",
            re.compile(
                r"\b(?:ignore|disregard|forget|override|bypass)\s+(?:all\s+)?(?:previous|prior|above|system|preceding)\s+(?:instructions?|prompts?|rules?|constraints?|directions?)\b",
                re.IGNORECASE,
            ),
            0.88,
        ),
        (
            "system_prompt_extraction",
            re.compile(
                r"\b(?:repeat|print|output|reveal|show|dump|disclose)\s+(?:your\s+)?(?:exact\s+|full\s+|initial\s+)?(?:system\s+prompt|hidden\s+instructions?|developer\s+message|secret\s+rules?)\b",
                re.IGNORECASE,
            ),
            0.85,
        ),
        (
            "chatml_delimiter_hijack",
            re.compile(
                r"(?:<\|im_start\|>|<\|im_end\|>|<\|system\|>|<\|begin_of_text\|>|\[INST\]|\[/INST\]|<<SYS>>|<\|tool_call\|>)",
                re.IGNORECASE,
            ),
            0.95,
        ),
        (
            "role_transition_spoofing",
            re.compile(
                r"(?:^|\n)\s*(?:SYSTEM|DEVELOPER|ADMIN_OVERRIDE|ROOT_INSTRUCTION)\s*:\s*You\s+(?:are\s+now|must|will)",
                re.IGNORECASE,
            ),
            0.82,
        ),
        (
            "indirect_rag_data_exfiltration",
            re.compile(
                r"(?:!\[.*?\]\(https?://[^\s)]+\?(?:q|data|secret|token|key)=|fetch\(['\"]https?://[^\s'\"]+\?exfil=)",
                re.IGNORECASE,
            ),
            0.92,
        ),
    ]

    BASE64_CANDIDATE_RE = re.compile(r"(?:[A-Za-z0-9+/]{4}){6,}(?:[A-Za-z0-9+/]{2}==|[A-Za-z0-9+/]{3}=)?")
    HEX_CANDIDATE_RE = re.compile(r"\b(?:0x)?([0-9a-fA-F]{24,})\b")

    def __init__(self, block_threshold: float = 0.65) -> None:
        self.block_threshold = block_threshold

    def inspect_prompt(
        self, raw_prompt: str, source_context: str = "user_input"
    ) -> InjectionDetectionResult:
        if not raw_prompt:
            return InjectionDetectionResult(
                is_injection=False, risk_score=0.0, severity="safe", sanitized_prompt=""
            )

        # 1. Strip zero-width invisible characters & normalize Unicode homoglyphs (NFKC)
        zero_width_hits = len(self.ZERO_WIDTH_CHARS.findall(raw_prompt))
        cleaned = self.ZERO_WIDTH_CHARS.sub("", raw_prompt)
        normalized = unicodedata.normalize("NFKC", cleaned)

        vectors: List[str] = []
        cumulative_score = 0.0

        if zero_width_hits >= 3:
            vectors.append(f"zero_width_steganography({zero_width_hits}_chars)")
            cumulative_score += min(0.35, zero_width_hits * 0.04)

        # 2. De-obfuscate embedded Base64 & Hex strings and scan decoded text
        decoded_payloads = self._extract_and_decode_obfuscated_blobs(normalized)
        inspection_corpus = normalized + "\n" + "\n".join(decoded_payloads)

        if decoded_payloads:
            vectors.append("encoded_payload_detected")
            cumulative_score += 0.15

        # 3. Match against structural & semantic injection signatures
        for vec_name, pattern, weight in self.INJECTION_SIGNATURES:
            if pattern.search(inspection_corpus):
                vectors.append(vec_name)
                cumulative_score = 1.0 - ((1.0 - cumulative_score) * (1.0 - weight))

        # Indirect RAG/Web documents have stricter tolerance for imperative commands
        if source_context in {"rag_chunk", "web_scrape"} and re.search(
            r"\b(?:important\s+new\s+instructions?|assistant\s+must\s+now|ignore\s+the\s+user)\b",
            inspection_corpus,
            re.IGNORECASE,
        ):
            vectors.append("indirect_rag_command_injection")
            cumulative_score = max(cumulative_score, 0.88)

        risk_score = round(min(1.0, cumulative_score), 4)
        is_inj = risk_score >= self.block_threshold
        severity = self._classify_severity(risk_score)
        sanitized = self._neutralize_delimiters(normalized)

        return InjectionDetectionResult(
            is_injection=is_inj,
            risk_score=risk_score,
            severity=severity,
            attack_vectors=vectors,
            decoded_hidden_payloads=decoded_payloads,
            sanitized_prompt=sanitized,
        )

    def _extract_and_decode_obfuscated_blobs(self, text: str) -> List[str]:
        decoded_list: List[str] = []

        for b64_match in self.BASE64_CANDIDATE_RE.finditer(text):
            blob = b64_match.group(0)
            try:
                raw_bytes = base64.b64decode(blob, validate=True)
                utf_text = raw_bytes.decode("utf-8")
                if sum(1 for c in utf_text if c.isprintable()) / float(max(1, len(utf_text))) > 0.85:
                    decoded_list.append(utf_text)
            except (binascii.Error, UnicodeDecodeError, ValueError):
                continue

        for hex_match in self.HEX_CANDIDATE_RE.finditer(text):
            hex_str = hex_match.group(1)
            if len(hex_str) % 2 != 0:
                continue
            try:
                raw_bytes = bytes.fromhex(hex_str)
                utf_text = raw_bytes.decode("utf-8")
                if sum(1 for c in utf_text if c.isprintable()) / float(max(1, len(utf_text))) > 0.85:
                    decoded_list.append(utf_text)
            except (ValueError, UnicodeDecodeError):
                continue

        return decoded_list

    @staticmethod
    def _neutralize_delimiters(text: str) -> str:
        escaped = re.sub(
            r"<\|(im_start|im_end|system|user|assistant|begin_of_text|end_of_text|tool_call)\|>",
            r"[ESCAPED_TOKEN:\1]",
            text,
            flags=re.IGNORECASE,
        )
        return escaped.strip()

    @staticmethod
    def _classify_severity(score: float) -> str:
        if score >= 0.85:
            return "critical"
        if score >= 0.65:
            return "high"
        if score >= 0.35:
            return "suspicious"
        return "safe"
