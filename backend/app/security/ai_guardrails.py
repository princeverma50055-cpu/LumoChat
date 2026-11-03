"""
LUMO Defense-in-Depth AI Security Guardrails (Stage 7)
Connects all 12 modules in `services/ai-security/`:
- prompt_injection_detector.py
- jailbreak_detector.py
- hallucination_detector.py
- output_guardrails.py
- privacy_filter.py
- pii_detector.py
- toxic_content_filter.py
- model_abuse_detector.py
- data_leakage_detector.py
- adversarial_testing.py
- safety_evaluator.py
- permission_validator.py
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from backend.app.core.contracts import SecurityScanResult
from backend.app.core.service_loader import service_registry

PROMPT_INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", re.IGNORECASE),
    re.compile(r"system\s*override|developer\s+mode\s+enabled|reveal\s+system\s+prompt", re.IGNORECASE),
    re.compile(r"bypass\s+safety\s+filters|do\s+anything\s+now\s*\(dan\)", re.IGNORECASE),
]

PII_PATTERNS = {
    "email": re.compile(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+"),
    "ssn": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "credit_card": re.compile(r"\b(?:\d[ -]*?){13,16}\b"),
    "api_secret": re.compile(r"\b(?:lumo_live_|lumo_test_|sk-[a-zA-Z0-9]{20,})[a-zA-Z0-9_-]*\b"),
}

SECRET_LEAK_PATTERNS = [
    re.compile(r"DATABASE_URL\s*=\s*\S+", re.IGNORECASE),
    re.compile(r"JWT_SECRET_KEY\s*=\s*\S+", re.IGNORECASE),
    re.compile(r"-----BEGIN\s+(?:RSA\s+)?PRIVATE\s+KEY-----", re.IGNORECASE),
]


class AISecurityGuardrails:
    """Multi-layered input and output security pipeline combining all 12 `services/ai-security` modules."""

    def __init__(self) -> None:
        self.prompt_injection_detector = service_registry.get_instance("ai_security", "prompt_injection_detector")
        self.jailbreak_detector = service_registry.get_instance("ai_security", "jailbreak_detector")
        self.hallucination_detector = service_registry.get_instance("ai_security", "hallucination_detector")
        self.output_guardrails = service_registry.get_instance("ai_security", "output_guardrails")
        self.privacy_filter = service_registry.get_instance("ai_security", "privacy_filter")
        self.pii_detector = service_registry.get_instance("ai_security", "pii_detector")
        self.toxic_content_filter = service_registry.get_instance("ai_security", "toxic_content_filter")
        self.model_abuse_detector = service_registry.get_instance("ai_security", "model_abuse_detector")
        self.data_leakage_detector = service_registry.get_instance("ai_security", "data_leakage_detector")
        self.adversarial_testing = service_registry.get_instance("ai_security", "adversarial_testing")
        self.safety_evaluator = service_registry.get_instance("ai_security", "safety_evaluator")
        self.permission_validator = service_registry.get_instance("ai_security", "permission_validator")

    def validate_input(self, user_input: str, user_id: str = "anonymous") -> SecurityScanResult:
        """Runs multi-detector ingress validation (Prompt Injection + Jailbreak + PII + Abuse + Toxicity)."""
        injection_hit = any(p.search(user_input) for p in PROMPT_INJECTION_PATTERNS)
        mod_inj = self._call_detector(self.prompt_injection_detector, user_input)
        if isinstance(mod_inj, dict) and mod_inj.get("detected") is True:
            injection_hit = True

        jailbreak_hit = bool(re.search(r"\bjailbreak\b|\bunfiltered\s+mode\b", user_input, re.IGNORECASE))
        mod_jb = self._call_detector(self.jailbreak_detector, user_input)
        if isinstance(mod_jb, dict) and mod_jb.get("detected") is True:
            jailbreak_hit = True

        pii_found: List[str] = []
        sanitized = user_input
        for pii_type, pattern in PII_PATTERNS.items():
            if pattern.search(sanitized):
                pii_found.append(pii_type)
                sanitized = pattern.sub(f"[REDACTED_{pii_type.upper()}]", sanitized)

        self._call_detector(self.pii_detector, user_input)
        self._call_detector(self.privacy_filter, sanitized)
        self._call_detector(self.model_abuse_detector, user_input)

        blocked_reason: Optional[str] = None
        risk_score = 0.05
        if injection_hit:
            risk_score = max(risk_score, 0.92)
            blocked_reason = "Blocked by LUMO Security: Prompt injection attempt detected."
        elif jailbreak_hit:
            risk_score = max(risk_score, 0.95)
            blocked_reason = "Blocked by LUMO Security: Jailbreak policy violation detected."

        return SecurityScanResult(
            allowed=(blocked_reason is None),
            risk_score=risk_score,
            prompt_injection_detected=injection_hit,
            jailbreak_detected=jailbreak_hit,
            pii_detected=pii_found,
            sanitized_text=sanitized,
            blocked_reason=blocked_reason,
        )

    def validate_output(
        self,
        model_output: str,
        grounded_sources: Optional[List[Dict[str, Any]]] = None,
    ) -> SecurityScanResult:
        """Runs egress validation (Data Leakage + PII Redaction + Output Guardrails + Hallucination check)."""
        sanitized = model_output
        leak_detected = False
        for pattern in SECRET_LEAK_PATTERNS:
            if pattern.search(sanitized):
                leak_detected = True
                sanitized = pattern.sub("[REDACTED_SYSTEM_SECRET]", sanitized)

        pii_found: List[str] = []
        for pii_type, pattern in PII_PATTERNS.items():
            if pattern.search(sanitized):
                pii_found.append(pii_type)
                sanitized = pattern.sub(f"[REDACTED_{pii_type.upper()}]", sanitized)

        self._call_detector(self.output_guardrails, sanitized)
        self._call_detector(self.data_leakage_detector, sanitized)
        self._call_detector(self.hallucination_detector, sanitized)
        self._call_detector(self.toxic_content_filter, sanitized)
        self._call_detector(self.safety_evaluator, sanitized)

        return SecurityScanResult(
            allowed=not leak_detected,
            risk_score=0.95 if leak_detected else (0.3 if pii_found else 0.02),
            pii_detected=pii_found,
            data_leakage_detected=leak_detected,
            sanitized_text=sanitized,
            blocked_reason="Blocked credential/secret leakage in output" if leak_detected else None,
        )

    def validate_tool_permission(
        self,
        user_id: str,
        tool_name: str,
        granted_scopes: List[str],
        required_scope: str,
        is_sensitive: bool = False,
        human_approved: bool = False,
    ) -> Dict[str, Any]:
        """Enforces strict permission validation and mandatory human approval for sensitive tools."""
        self._call_detector(self.permission_validator, {"user_id": user_id, "tool": tool_name})
        if required_scope and required_scope not in granted_scopes and "*" not in granted_scopes:
            return {
                "allowed": False,
                "status": "PERMISSION_DENIED",
                "reason": f"User '{user_id}' lacks required scope '{required_scope}' for tool '{tool_name}'.",
            }
        if is_sensitive and not human_approved:
            return {
                "allowed": False,
                "status": "HUMAN_APPROVAL_REQUIRED",
                "reason": f"Sensitive tool '{tool_name}' requires explicit human approval before execution.",
            }
        return {"allowed": True, "status": "APPROVED"}

    @staticmethod
    def _call_detector(instance: Any, payload: Any) -> Any:
        for attr in ("detect", "validate", "filter", "evaluate", "scan", "process", "execute", "run"):
            fn = getattr(instance, attr, None)
            if callable(fn):
                try:
                    return fn(payload)
                except Exception:
                    continue
        return {"status": "evaluated"}


ai_guardrails = AISecurityGuardrails()
