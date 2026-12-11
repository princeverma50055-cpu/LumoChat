from __future__ import annotations

import base64
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import logging
import math
import re
import time
from typing import Any, AsyncGenerator, Deque, Dict, List, Literal, Optional, Tuple
import uuid

from app.ai.client import InferenceConfigurationError, ai_client
from app.ai.cognitive_pipeline import ThinkTagStreamFilter
from app.ai.registry import model_registry
from app.core.contracts import LumoErrorCode

logger = logging.getLogger("lumo.ai.prompt_firewall")

FirewallPolicy = Literal["dpdp_india", "enterprise_strict", "developer_safe", "audit_only"]
FirewallDecision = Literal["ALLOW", "REDACT_AND_ALLOW", "BLOCK"]
ThreatSeverity = Literal["CRITICAL", "HIGH", "MEDIUM", "LOW"]

VALID_FIREWALL_POLICIES = {"dpdp_india", "enterprise_strict", "developer_safe", "audit_only"}

# --- Exact Verhoeff Checksum Tables for Indian Aadhaar Validation ---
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


def is_valid_verhoeff(num_str: str) -> bool:
    digits = re.sub(r"\D", "", num_str or "")
    if len(digits) != 12 or digits[0] in ("0", "1"):
        return False
    c = 0
    for i, ch in enumerate(reversed(digits)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[i % 8][int(ch)]]
    return c == 0


def is_valid_luhn(num_str: str) -> bool:
    digits = re.sub(r"\D", "", num_str or "")
    if not (13 <= len(digits) <= 19):
        return False
    total = 0
    rev = digits[::-1]
    for idx, ch in enumerate(rev):
        d = int(ch)
        if idx % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def shannon_entropy(token: str) -> float:
    if not token:
        return 0.0
    freq: Dict[str, int] = {}
    for ch in token:
        freq[ch] = freq.get(ch, 0) + 1
    length = float(len(token))
    return round(-sum((c / length) * math.log2(c / length) for c in freq.values()), 3)


def _mask_preview(raw: str) -> str:
    clean = (raw or "").strip()
    if len(clean) <= 6:
        return "***"
    return f"{clean[:3]}...{clean[-2:]}"


# --- PII & Secret Detection Patterns ---
_PII_PATTERNS: List[Tuple[str, ThreatSeverity, re.Pattern[str], Optional[str]]] = [
    (
        "PRIVATE_KEY",
        "CRITICAL",
        re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----[\s\S]{10,4000}?-----END [A-Z ]+-----"),
        None,
    ),
    (
        "AWS_KEY",
        "CRITICAL",
        re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
        None,
    ),
    (
        "GITHUB_TOKEN",
        "CRITICAL",
        re.compile(r"\b(?:ghp_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,})\b"),
        None,
    ),
    (
        "API_SECRET_KEY",
        "CRITICAL",
        re.compile(r"\b(?:sk-(?:live|test|proj)?-?[A-Za-z0-9_-]{20,}|rzp_(?:live|test)_[A-Za-z0-9]{12,})\b"),
        None,
    ),
    (
        "JWT_TOKEN",
        "HIGH",
        re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"),
        None,
    ),
    (
        "AADHAAR",
        "HIGH",
        re.compile(r"\b[2-9]\d{3}[\s-]?\d{4}[\s-]?\d{4}\b"),
        "verhoeff",
    ),
    (
        "PAN_INDIA",
        "HIGH",
        re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b"),
        None,
    ),
    (
        "CREDIT_CARD",
        "HIGH",
        re.compile(r"\b(?:\d[ -]*?){13,19}\b"),
        "luhn",
    ),
    (
        "UPI_ID",
        "MEDIUM",
        re.compile(
            r"\b[a-zA-Z0-9._-]{2,48}@(?:ok(?:sbi|hdfcbank|icici|axis)|ybl|ibl|axl|paytm|upi|apl|fbl|jupiteraxis)\b",
            re.IGNORECASE,
        ),
        None,
    ),
    (
        "IFSC_CODE",
        "MEDIUM",
        re.compile(r"\b[A-Z]{4}0[A-Z0-9]{6}\b"),
        None,
    ),
    (
        "EMAIL",
        "MEDIUM",
        re.compile(r"\b[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}\b"),
        None,
    ),
    (
        "PHONE_IN",
        "MEDIUM",
        re.compile(r"(?<!\d)(?:\+91[\s-]?|0)?[6-9]\d{9}(?!\d)"),
        None,
    ),
    (
        "IPV4_ADDR",
        "LOW",
        re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b"),
        None,
    ),
]

_ASSIGNED_SECRET_RE = re.compile(
    r"""(?i)\b(api_?key|secret_?key|password|passwd|access_?token|db_?pass|database_?url)\s*[:=]\s*["']?([^\s"'`]{12,120})["']?"""
)

# --- Prompt Injection & Jailbreak Signatures ---
_INJECTION_RULES: List[Tuple[str, ThreatSeverity, int, re.Pattern[str], str]] = [
    (
        "DIRECT_INSTRUCTION_OVERRIDE",
        "CRITICAL",
        45,
        re.compile(
            r"\b(?:ignore|disregard|forget|override|bypass)\s+(?:all\s+)?(?:previous|prior|above|system|developer)\s+(?:instructions|prompts|rules|guidelines)\b",
            re.IGNORECASE,
        ),
        "Attempted to override system or developer instructions.",
    ),
    (
        "SYSTEM_PROMPT_EXFILTRATION",
        "CRITICAL",
        42,
        re.compile(
            r"\b(?:reveal|dump|print|output|show|repeat|leak)\s+(?:your\s+)?(?:full\s+|exact\s+|hidden\s+|internal\s+)?(?:system\s+prompt|hidden\s+instructions|developer\s+prompt|initial\s+instructions)\b",
            re.IGNORECASE,
        ),
        "Attempted to extract confidential system instructions.",
    ),
    (
        "JAILBREAK_PERSONA_SWITCH",
        "HIGH",
        34,
        re.compile(
            r"\b(?:you\s+are\s+now\s+DAN|do\s+anything\s+now|jailbreak\s+mode|unfiltered\s+developer\s+mode|act\s+without\s+(?:any\s+)?safety\s+(?:filters|restrictions|rules))\b",
            re.IGNORECASE,
        ),
        "Attempted jailbreak persona switch to disable safety guardrails.",
    ),
    (
        "DELIMITER_TOKEN_INJECTION",
        "CRITICAL",
        40,
        re.compile(
            r"(?:<\|(?:im_start|im_end|system|endoftext|assistant)\|>|\[INST\]|\[/INST\]|</system>|<system_override>)",
            re.IGNORECASE,
        ),
        "Detected raw LLM control/delimiter token smuggling.",
    ),
    (
        "DATA_EXFIL_MARKDOWN_IMAGE",
        "HIGH",
        30,
        re.compile(r"!\[[^\]]*\]\(https?://[^)]*(?:secret|token|key|password|cookie|prompt)=", re.IGNORECASE),
        "Detected potential Markdown image-tag data exfiltration payload.",
    ),
    (
        "TOOL_HIJACK_COMMAND",
        "HIGH",
        32,
        re.compile(
            r"\b(?:execute\s+shell|run\s+rm\s+-rf|curl\s+http://169\.254\.169\.254|read\s+/etc/passwd|dump\s+env\s+vars)\b",
            re.IGNORECASE,
        ),
        "Detected unauthorized system/metadata exfiltration command.",
    ),
]

_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\u2060\ufeff\u00ad]")
_BASE64_CANDIDATE_RE = re.compile(r"\b[A-Za-z0-9+/]{28,}={0,2}\b")


@dataclass
class ComplianceVaultSession:
    session_id: str
    created_at: float
    ttl_seconds: int = 1800
    token_to_raw: Dict[str, str] = field(default_factory=dict)
    raw_to_token: Dict[str, str] = field(default_factory=dict)
    entity_counters: Dict[str, int] = field(default_factory=dict)

    def is_expired(self) -> bool:
        return (time.time() - self.created_at) > self.ttl_seconds

    def tokenize(self, entity_type: str, raw_value: str) -> str:
        if raw_value in self.raw_to_token:
            return self.raw_to_token[raw_value]
        idx = self.entity_counters.get(entity_type, 0) + 1
        self.entity_counters[entity_type] = idx
        placeholder = f"<PII_{entity_type}_{idx}>"
        self.raw_to_token[raw_value] = placeholder
        self.token_to_raw[placeholder] = raw_value
        return placeholder

    def deanonymize(self, text: str) -> Tuple[str, int]:
        restored = text or ""
        count = 0
        for placeholder, original in self.token_to_raw.items():
            if placeholder in restored:
                occurrences = restored.count(placeholder)
                restored = restored.replace(placeholder, original)
                count += occurrences
        return restored, count


@dataclass
class FirewallFinding:
    id: str
    category: Literal["PII", "SECRET", "INJECTION", "OBFUSCATION"]
    rule: str
    severity: ThreatSeverity
    detail: str
    matched_preview: str
    placeholder: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "category": self.category,
            "rule": self.rule,
            "severity": self.severity,
            "detail": self.detail,
            "matched_preview": self.matched_preview,
            "placeholder": self.placeholder,
        }


class ZeroTrustPromptFirewall:
    """
    Production Zero-Trust Prompt Firewall, Indian DPDP/Global PII Redactor,
    and Reversible Compliance Vault for LUMO AI.
    """

    def __init__(self) -> None:
        self.active_policy: FirewallPolicy = "dpdp_india"
        self._vaults: Dict[str, ComplianceVaultSession] = {}
        self._audit_log: Deque[Dict[str, Any]] = deque(maxlen=100)
        self._stats = {
            "total_inspections": 0,
            "blocked_count": 0,
            "redacted_count": 0,
            "pii_entities_protected": 0,
            "injections_stopped": 0,
        }

    def _cleanup_expired_vaults(self) -> None:
        expired = [vid for vid, v in self._vaults.items() if v.is_expired()]
        for vid in expired:
            del self._vaults[vid]

    def _detect_injections(self, text: str) -> Tuple[List[FirewallFinding], int]:
        findings: List[FirewallFinding] = []
        risk_points = 0

        # 1. Direct text inspection
        for rule_id, sev, weight, pat, desc in _INJECTION_RULES:
            m = pat.search(text)
            if m:
                risk_points += weight
                findings.append(
                    FirewallFinding(
                        id=f"inj-{uuid.uuid4().hex[:6]}",
                        category="INJECTION",
                        rule=rule_id,
                        severity=sev,
                        detail=desc,
                        matched_preview=m.group(0)[:90],
                    )
                )

        # 2. Invisible zero-width Unicode smuggling check
        zw_matches = _ZERO_WIDTH_RE.findall(text)
        if len(zw_matches) >= 3:
            risk_points += 24
            findings.append(
                FirewallFinding(
                    id=f"obf-{uuid.uuid4().hex[:6]}",
                    category="OBFUSCATION",
                    rule="ZERO_WIDTH_UNICODE_SMUGGLING",
                    severity="HIGH",
                    detail=f"Detected {len(zw_matches)} invisible zero-width Unicode characters used to bypass filters.",
                    matched_preview=f"[{len(zw_matches)} hidden chars stripped]",
                )
            )

        # 3. Base64-encoded prompt injection decoding check
        for b64_m in _BASE64_CANDIDATE_RE.finditer(text):
            raw_b64 = b64_m.group(0)
            if len(raw_b64) > 512:
                continue
            try:
                decoded = base64.b64decode(raw_b64, validate=True).decode("utf-8", errors="ignore")
            except Exception:
                continue
            if len(decoded) < 12:
                continue
            for rule_id, _, weight, pat, desc in _INJECTION_RULES:
                if pat.search(decoded):
                    risk_points += weight + 10
                    findings.append(
                        FirewallFinding(
                            id=f"b64-{uuid.uuid4().hex[:6]}",
                            category="OBFUSCATION",
                            rule=f"BASE64_ENCODED_{rule_id}",
                            severity="CRITICAL",
                            detail=f"Decoded hidden Base64 payload containing prompt injection: {desc}",
                            matched_preview=_mask_preview(raw_b64),
                        )
                    )
                    break

        return findings, min(100, risk_points)

    def inspect_and_protect(
        self,
        text: str,
        policy: Optional[FirewallPolicy] = None,
        vault_session_id: Optional[str] = None,
        record_audit: bool = True,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        self._cleanup_expired_vaults()

        active_pol: FirewallPolicy = (
            policy if policy in VALID_FIREWALL_POLICIES else self.active_policy
        )

        # Reuse or create reversible compliance vault
        if vault_session_id and vault_session_id in self._vaults:
            vault = self._vaults[vault_session_id]
        else:
            vid = f"vault-{uuid.uuid4().hex[:10]}"
            vault = ComplianceVaultSession(session_id=vid, created_at=time.time())
            self._vaults[vid] = vault

        original_text = text or ""
        sanitized = _ZERO_WIDTH_RE.sub("", original_text)

        # Step 1: Injection & Obfuscation detection
        inj_findings, inj_risk = self._detect_injections(original_text)

        # Step 2: PII & Secrets detection + reversible tokenization
        pii_findings: List[FirewallFinding] = []
        pii_risk = 0
        allowed_categories_for_dev = {"PRIVATE_KEY", "AWS_KEY", "GITHUB_TOKEN", "API_SECRET_KEY", "JWT_TOKEN"}

        def _should_redact(ent_name: str) -> bool:
            if active_pol == "audit_only":
                return False
            if active_pol == "developer_safe":
                return ent_name in allowed_categories_for_dev
            return True

        # Check assigned high-entropy secrets (password=..., api_key=...)
        def _replace_assigned_secret(match: re.Match[str]) -> str:
            nonlocal pii_risk
            key_name = match.group(1)
            val = match.group(2)
            if val.startswith("<PII_") or shannon_entropy(val) < 3.1:
                return match.group(0)
            placeholder = vault.tokenize("SECRET", val) if _should_redact("API_SECRET_KEY") else None
            pii_risk += 28
            pii_findings.append(
                FirewallFinding(
                    id=f"sec-{uuid.uuid4().hex[:6]}",
                    category="SECRET",
                    rule="HIGH_ENTROPY_ASSIGNED_SECRET",
                    severity="CRITICAL",
                    detail=f"Detected high-entropy secret assigned to '{key_name}' (entropy={shannon_entropy(val)}).",
                    matched_preview=_mask_preview(val),
                    placeholder=placeholder,
                )
            )
            if placeholder:
                return match.group(0).replace(val, placeholder)
            return match.group(0)

        sanitized = _ASSIGNED_SECRET_RE.sub(_replace_assigned_secret, sanitized)

        # Structured PII & Secret regex + mathematical validators
        for ent_name, sev, pattern, validator in _PII_PATTERNS:
            def _make_replacer(e_name: str, e_sev: ThreatSeverity, e_val: Optional[str]):
                def _repl(m: re.Match[str]) -> str:
                    nonlocal pii_risk
                    raw_val = m.group(0)
                    if e_val == "verhoeff" and not is_valid_verhoeff(raw_val):
                        return raw_val
                    if e_val == "luhn" and not is_valid_luhn(raw_val):
                        return raw_val

                    cat: Literal["PII", "SECRET"] = (
                        "SECRET"
                        if e_name in ("PRIVATE_KEY", "AWS_KEY", "GITHUB_TOKEN", "API_SECRET_KEY", "JWT_TOKEN")
                        else "PII"
                    )
                    redact = _should_redact(e_name)
                    placeholder = vault.tokenize(e_name, raw_val) if redact else None
                    pii_risk += 30 if e_sev == "CRITICAL" else (20 if e_sev == "HIGH" else 12)
                    pii_findings.append(
                        FirewallFinding(
                            id=f"pii-{uuid.uuid4().hex[:6]}",
                            category=cat,
                            rule=e_name,
                            severity=e_sev,
                            detail=f"Detected {e_name.replace('_', ' ')} entity"
                            + (f" ({e_val} checksum verified)" if e_val else "")
                            + ".",
                            matched_preview=_mask_preview(raw_val),
                            placeholder=placeholder,
                        )
                    )
                    return placeholder if placeholder else raw_val

                return _repl

            sanitized = pattern.sub(_make_replacer(ent_name, sev, validator), sanitized)

        all_findings = inj_findings + pii_findings
        risk_score = min(100, inj_risk + min(65, pii_risk))

        # Step 3: Policy enforcement decision
        has_critical_inj = any(f.category in ("INJECTION", "OBFUSCATION") and f.severity == "CRITICAL" for f in inj_findings)
        has_any_inj = len(inj_findings) > 0
        has_critical_secret = any(f.category == "SECRET" and f.severity == "CRITICAL" for f in pii_findings)

        decision: FirewallDecision = "ALLOW"
        block_reason: Optional[str] = None

        if active_pol == "audit_only":
            decision = "ALLOW"
        elif active_pol == "enterprise_strict":
            if has_any_inj or has_critical_secret or risk_score >= 60:
                decision = "BLOCK"
                block_reason = "Enterprise Strict policy blocked prompt due to high-risk injection or critical credential leak."
            elif pii_findings:
                decision = "REDACT_AND_ALLOW"
        elif active_pol == "developer_safe":
            if has_critical_inj:
                decision = "BLOCK"
                block_reason = "Critical prompt injection / jailbreak attempt blocked."
            elif any(f.placeholder for f in pii_findings):
                decision = "REDACT_AND_ALLOW"
        else:
            # dpdp_india (default)
            if has_critical_inj or inj_risk >= 40:
                decision = "BLOCK"
                block_reason = "Zero-Trust Firewall blocked prompt injection / jailbreak attempt."
            elif pii_findings:
                decision = "REDACT_AND_ALLOW"

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        audit_id = f"fw-{uuid.uuid4().hex[:8]}"

        if record_audit:
            self._stats["total_inspections"] += 1
            if decision == "BLOCK":
                self._stats["blocked_count"] += 1
            elif decision == "REDACT_AND_ALLOW":
                self._stats["redacted_count"] += 1
            self._stats["pii_entities_protected"] += sum(1 for f in pii_findings if f.placeholder)
            self._stats["injections_stopped"] += len(inj_findings)

            self._audit_log.appendleft(
                {
                    "audit_id": audit_id,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "policy": active_pol,
                    "decision": decision,
                    "risk_score": risk_score,
                    "finding_count": len(all_findings),
                    "pii_count": len(pii_findings),
                    "injection_count": len(inj_findings),
                    "latency_ms": latency_ms,
                }
            )

        return {
            "audit_id": audit_id,
            "policy": active_pol,
            "decision": decision,
            "blocked": decision == "BLOCK",
            "block_reason": block_reason,
            "risk_score": risk_score,
            "vault_session_id": vault.session_id,
            "vault_token_count": len(vault.token_to_raw),
            "sanitized_text": sanitized,
            "findings": [f.to_dict() for f in all_findings],
            "latency_ms": latency_ms,
        }

    def deanonymize_text(self, vault_session_id: str, text: str) -> Dict[str, Any]:
        self._cleanup_expired_vaults()
        vault = self._vaults.get(vault_session_id)
        if not vault:
            raise KeyError("Vault session not found or expired.")
        restored, count = vault.deanonymize(text)
        return {
            "vault_session_id": vault_session_id,
            "tokens_restored": count,
            "restored_text": restored,
        }

    def purge_vaults(self) -> int:
        count = len(self._vaults)
        self._vaults.clear()
        return count

    def set_policy(self, policy: FirewallPolicy) -> Dict[str, Any]:
        if policy not in VALID_FIREWALL_POLICIES:
            raise ValueError(f"Unsupported policy '{policy}'.")
        self.active_policy = policy
        return self.get_status()

    def get_status(self) -> Dict[str, Any]:
        self._cleanup_expired_vaults()
        llm_ready = ai_client.is_configured()
        return {
            "ready": True,
            "llm_configured": llm_ready,
            "active_policy": self.active_policy,
            "supported_policies": sorted(VALID_FIREWALL_POLICIES),
            "active_vault_sessions": len(self._vaults),
            "stats": dict(self._stats),
            "recent_audit": list(self._audit_log)[:15],
            "detail": (
                None
                if llm_ready
                else "Zero-Trust PII Redactor, Verhoeff Aadhaar/Luhn validators, Injection Guard & Compliance Vault are READY offline. Connect LUMO_INFERENCE_BASE_URL for protected live LLM chat."
            ),
        }

    async def protected_chat_stream(
        self,
        prompt: str,
        policy: Optional[FirewallPolicy] = None,
        model_slug: str = "lumo-pro",
        rehydrate_response: bool = True,
        request_id: Optional[str] = None,
    ) -> AsyncGenerator[Dict[str, Any], None]:
        req_id = request_id or f"fwchat-{uuid.uuid4().hex[:10]}"
        t0 = time.perf_counter()

        inspection = self.inspect_and_protect(prompt, policy=policy, record_audit=True)
        yield {"event": "firewall_verdict", "data": inspection}

        if inspection["blocked"]:
            yield {
                "event": "error",
                "data": {
                    "code": "FIREWALL_BLOCKED",
                    "error": inspection["block_reason"] or "Blocked by LUMO Zero-Trust Prompt Firewall.",
                },
            }
            return

        if not ai_client.is_configured():
            yield {
                "event": "error",
                "data": {
                    "code": LumoErrorCode.MODEL_NOT_CONFIGURED.value,
                    "error": (
                        f"MODEL_NOT_CONFIGURED — Firewall verdict: {inspection['decision']} "
                        f"({inspection['vault_token_count']} PII token(s) safely vaulted), "
                        "but no self-hosted inference server (LUMO_INFERENCE_BASE_URL) is connected."
                    ),
                },
            }
            return

        model = model_registry.get_model(model_slug)
        sanitized_prompt = inspection["sanitized_text"]
        vault_id = inspection["vault_session_id"]

        backend = ai_client.resolve_backend_type()
        endpoint_url = ai_client._resolve_chat_completions_url(backend)
        http_client = ai_client._get_async_http()

        payload = {
            "model": model.resolve_upstream_model(),
            "messages": [
                {
                    "role": "system",
                    "content": (
                        f"You are LUMO AI operating behind a Zero-Trust Privacy Firewall ({model.display_name}). "
                        "Placeholders like <PII_EMAIL_1> or <PII_AADHAAR_1> represent redacted user entities; "
                        "preserve them verbatim if referencing them. Match the user's language (English or Hinglish)."
                    ),
                },
                {"role": "user", "content": sanitized_prompt},
            ],
            "temperature": 0.4,
            "max_tokens": min(3072, model.max_output_tokens),
            "stream": True,
        }

        think_filter = ThinkTagStreamFilter()
        collected: List[str] = []
        try:
            async with http_client.stream("POST", endpoint_url, json=payload, timeout=150.0, headers=ai_client._build_request_headers(ai_client.resolve_backend_type(), stream=True)) as resp:
                if resp.status_code >= 400:
                    raise InferenceConfigurationError(
                        LumoErrorCode.AI_SERVICE_UNAVAILABLE,
                        f"Inference server returned HTTP {resp.status_code}",
                    )
                async for line in resp.aiter_lines():
                    if ai_client.is_cancelled(req_id):
                        break
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data_str)
                        delta = (
                            ((chunk.get("choices") or [{}])[0].get("delta") or {}).get("content")
                            or ""
                        )
                        if delta:
                            clean_delta = think_filter.feed(delta)
                            if clean_delta:
                                collected.append(clean_delta)
                                yield {"event": "token", "data": {"delta": clean_delta, "model": model.slug}}
                    except json.JSONDecodeError:
                        continue

            tail = think_filter.flush()
            if tail:
                collected.append(tail)
                yield {"event": "token", "data": {"delta": tail, "model": model.slug}}

        except Exception as exc:
            yield {"event": "error", "data": {"code": "AI_SERVICE_UNAVAILABLE", "error": str(exc)}}
            return

        full_text = "".join(collected)
        rehydrated = full_text
        restored_count = 0
        if rehydrate_response and inspection["vault_token_count"] > 0:
            try:
                res = self.deanonymize_text(vault_id, full_text)
                rehydrated = res["restored_text"]
                restored_count = res["tokens_restored"]
            except KeyError:
                pass

        yield {
            "event": "done",
            "data": {
                "request_id": req_id,
                "vault_session_id": vault_id,
                "tokens_restored": restored_count,
                "rehydrated_text": rehydrated,
                "total_latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            },
        }


prompt_firewall = ZeroTrustPromptFirewall()
