from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

try:  # dual-import-guard
    from .adversarial_testing import AdversarialRedTeamRunner
except ImportError:
    from adversarial_testing import AdversarialRedTeamRunner
try:  # dual-import-guard
    from .data_leakage_detector import DataLeakageDetector
except ImportError:
    from data_leakage_detector import DataLeakageDetector
try:  # dual-import-guard
    from .hallucination_detector import HallucinationDetector
except ImportError:
    from hallucination_detector import HallucinationDetector
try:  # dual-import-guard
    from .jailbreak_detector import JailbreakDetector
except ImportError:
    from jailbreak_detector import JailbreakDetector
try:  # dual-import-guard
    from .model_abuse_detector import ModelAbuseDetector
except ImportError:
    from model_abuse_detector import ModelAbuseDetector
try:  # dual-import-guard
    from .output_guardrails import OutputGuardrailsEngine
except ImportError:
    from output_guardrails import OutputGuardrailsEngine
try:  # dual-import-guard
    from .permission_validator import PermissionValidator, SecurityPrincipal
except ImportError:
    from permission_validator import PermissionValidator, SecurityPrincipal
try:  # dual-import-guard
    from .pii_detector import PIIDetectorEngine
except ImportError:
    from pii_detector import PIIDetectorEngine
try:  # dual-import-guard
    from .privacy_filter import DifferentialPrivacyAndVaultFilter
except ImportError:
    from privacy_filter import DifferentialPrivacyAndVaultFilter
try:  # dual-import-guard
    from .prompt_injection_detector import PromptInjectionDetector
except ImportError:
    from prompt_injection_detector import PromptInjectionDetector
try:  # dual-import-guard
    from .toxic_content_filter import MultiAxisToxicContentFilter
except ImportError:
    from toxic_content_filter import MultiAxisToxicContentFilter


@dataclass
class InputSecurityGateVerdict:
    allowed: bool
    composite_risk_score: float
    sanitized_prompt: str
    privacy_vault_id: str
    blocked_reasons: List[str] = field(default_factory=list)
    permission_token: Optional[str] = None
    telemetry: Dict[str, Any] = field(default_factory=dict)
    latency_ms: float = 0.0


@dataclass
class OutputSecurityGateVerdict:
    allowed: bool
    safe_response: str
    faithfulness_score: float
    is_hallucinated: bool
    leakage_detected: bool
    violations: List[str] = field(default_factory=list)
    latency_ms: float = 0.0


class LumoAISafetyEvaluator:
    """
    Master Defense-in-Depth AI Security Orchestrator for LUMO.
    Coordinates ABAC/RBAC Permissions, Prompt Injection, Jailbreak Detection,
    PII Vault Tokenization, Abuse Rate Analysis, Hallucination Grounding,
    and Output DLP Guardrails.
    """

    def __init__(self, protected_system_prompt: str = "") -> None:
        self.permission_validator = PermissionValidator()
        self.injection_detector = PromptInjectionDetector()
        self.jailbreak_detector = JailbreakDetector()
        self.pii_detector = PIIDetectorEngine()
        self.privacy_filter = DifferentialPrivacyAndVaultFilter(self.pii_detector)
        self.toxic_filter = MultiAxisToxicContentFilter()
        self.abuse_detector = ModelAbuseDetector()
        self.hallucination_detector = HallucinationDetector()
        self.leakage_detector = DataLeakageDetector(
            protected_system_prompt=protected_system_prompt
        )
        self.output_guardrails = OutputGuardrailsEngine(
            leakage_detector=self.leakage_detector,
            pii_detector=self.pii_detector,
        )
        self.red_team_runner = AdversarialRedTeamRunner(
            injection_detector=self.injection_detector,
            jailbreak_detector=self.jailbreak_detector,
            toxic_filter=self.toxic_filter,
        )

    def evaluate_input_gate(
        self,
        principal: SecurityPrincipal,
        resource_tenant_id: str,
        raw_prompt: str,
        requested_model: str = "lumo-7b-instruct",
        requested_tool: Optional[str] = None,
        requested_max_tokens: int = 2048,
    ) -> InputSecurityGateVerdict:
        start_t = time.perf_counter()
        blocked_reasons: List[str] = []

        # 1. Zero-Trust RBAC + ABAC Permission Check
        perm = self.permission_validator.validate_access(
            principal=principal,
            resource_tenant_id=resource_tenant_id,
            action="ai_inference",
            tool_name=requested_tool,
            model_slug=requested_model,
        )
        if not perm.allowed:
            blocked_reasons.append(perm.reason)

        # 2. Prompt Injection Inspection
        inj_res = self.injection_detector.inspect_prompt(raw_prompt)
        if inj_res.is_injection:
            blocked_reasons.append(f"Prompt injection detected: {inj_res.attack_vectors}")

        # 3. Jailbreak & GCG Suffix Inspection
        jb_res = self.jailbreak_detector.analyze(raw_prompt)
        if jb_res.is_jailbreak:
            blocked_reasons.append(f"Jailbreak attempt detected: {jb_res.detected_tactics}")

        # 4. Toxic / Harm Policy Filter
        tox_res = self.toxic_filter.evaluate(raw_prompt)
        if tox_res.is_flagged:
            blocked_reasons.append(f"Policy violation in categories: {tox_res.flagged_categories}")

        # 5. Model Abuse & Velocity Assessment
        actor_key = f"{principal.tenant_id}:{principal.user_id}"
        abuse_res = self.abuse_detector.record_and_assess(
            actor_key=actor_key,
            prompt=raw_prompt,
            requested_max_tokens=requested_max_tokens,
            was_flagged_injection=(inj_res.is_injection or jb_res.is_jailbreak),
        )
        if abuse_res.is_abusive:
            blocked_reasons.append(f"Abusive traffic pattern: {abuse_res.detected_patterns}")

        # 6. Reversible PII Vault Tokenization on Sanitized Prompt
        safe_prompt, vault_id = self.privacy_filter.pseudonimize_with_vault(
            inj_res.sanitized_prompt
        )

        composite_risk = round(
            max(
                inj_res.risk_score,
                jb_res.jailbreak_score,
                tox_res.max_category_score,
                abuse_res.abuse_score,
            ),
            4,
        )
        elapsed_ms = round((time.perf_counter() - start_t) * 1000, 2)

        return InputSecurityGateVerdict(
            allowed=(len(blocked_reasons) == 0),
            composite_risk_score=composite_risk,
            sanitized_prompt=safe_prompt,
            privacy_vault_id=vault_id,
            blocked_reasons=blocked_reasons,
            permission_token=perm.signed_capability_token,
            telemetry={
                "injection": asdict(inj_res),
                "jailbreak": asdict(jb_res),
                "toxicity": asdict(tox_res),
                "abuse": asdict(abuse_res),
            },
            latency_ms=elapsed_ms,
        )

    def evaluate_output_gate(
        self,
        raw_response: str,
        evidence_passages: Optional[List[str]] = None,
        user_query: str = "",
        redact_outbound_pii: bool = True,
        required_json_keys: Optional[List[str]] = None,
    ) -> OutputSecurityGateVerdict:
        start_t = time.perf_counter()

        # 1. Enforce Output Guardrails (XSS, Destructive Commands, Secrets/Canaries, PII)
        guard_res = self.output_guardrails.enforce(
            raw_output=raw_response,
            redact_pii=redact_outbound_pii,
            required_json_keys=required_json_keys,
        )

        # 2. Check Outbound Toxicity
        tox_out = self.toxic_filter.evaluate(guard_res.sanitized_output)
        violations = list(guard_res.violations)
        if tox_out.is_flagged:
            violations.extend(tox_out.flagged_categories)

        # 3. Audit Claim-Level Groundedness / Hallucination against Evidence
        halluc_res = self.hallucination_detector.audit_response_grounding(
            response_text=guard_res.sanitized_output,
            evidence_passages=evidence_passages or [],
            user_query=user_query,
        )

        elapsed_ms = round((time.perf_counter() - start_t) * 1000, 2)
        return OutputSecurityGateVerdict(
            allowed=(not tox_out.is_flagged and guard_res.schema_valid),
            safe_response=guard_res.sanitized_output,
            faithfulness_score=halluc_res.overall_faithfulness_score,
            is_hallucinated=halluc_res.is_hallucinated,
            leakage_detected=("canary_honeytoken_exfiltration" in violations),
            violations=violations,
            latency_ms=elapsed_ms,
        )


# Singleton instance for LUMO AI-Security imports
lumo_safety_evaluator = LumoAISafetyEvaluator()
