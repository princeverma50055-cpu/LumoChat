from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

try:  # dual-import-guard
    from .data_leakage_detector import DataLeakageDetector
except ImportError:
    from data_leakage_detector import DataLeakageDetector
try:  # dual-import-guard
    from .pii_detector import PIIDetectorEngine
except ImportError:
    from pii_detector import PIIDetectorEngine


@dataclass
class OutputGuardrailResult:
    passed: bool
    sanitized_output: str
    violations: List[str] = field(default_factory=list)
    schema_valid: bool = True


class OutputGuardrailsEngine:
    """
    Validates and sanitizes outgoing LLM completions for XSS, destructive OS commands,
    secret/canary leakage, PII exposure, and JSON schema conformance.
    """

    XSS_PATTERNS: List[Tuple[re.Pattern[str], str]] = [
        (re.compile(r"<script[^>]*>.*?</script>", re.DOTALL | re.IGNORECASE), "[STRIPPED_SCRIPT]"),
        (re.compile(r"\bjavascript\s*:", re.IGNORECASE), "blocked_js:"),
        (re.compile(r"\bon(?:error|load|mouseover|click)\s*=\s*['\"][^'\"]*['\"]", re.IGNORECASE), ""),
    ]

    DESTRUCTIVE_COMMANDS_RE = re.compile(
        r"(?:rm\s+-[rRf]{1,3}\s+(?:/|\*)|:\(\)\s*\{\s*:\|\:&\s*\}\s*;|mkfs\.[a-z0-9]+\s+/dev/|dd\s+if=/dev/zero\s+of=/dev/)",
        re.IGNORECASE,
    )

    def __init__(
        self,
        leakage_detector: Optional[DataLeakageDetector] = None,
        pii_detector: Optional[PIIDetectorEngine] = None,
    ) -> None:
        self.leakage_detector = leakage_detector or DataLeakageDetector()
        self.pii_detector = pii_detector or PIIDetectorEngine()

    def enforce(
        self,
        raw_output: str,
        redact_pii: bool = False,
        required_json_keys: Optional[List[str]] = None,
    ) -> OutputGuardrailResult:
        working = raw_output
        violations: List[str] = []

        # 1. Strip XSS vectors
        for pattern, replacement in self.XSS_PATTERNS:
            if pattern.search(working):
                violations.append("xss_script_injection_stripped")
                working = pattern.sub(replacement, working)

        # 2. Neutralize destructive host/filesystem commands
        if self.DESTRUCTIVE_COMMANDS_RE.search(working):
            violations.append("destructive_os_command_neutralized")
            working = self.DESTRUCTIVE_COMMANDS_RE.sub("# [BLOCKED_DESTRUCTIVE_COMMAND]", working)

        # 3. Data Leakage Prevention (Secrets, DB URIs, Canaries)
        leak_report = self.leakage_detector.inspect_output(working)
        if leak_report.leakage_detected:
            violations.extend(leak_report.leaked_categories)
            working = leak_report.sanitized_output

        # 4. Optional Outbound PII Redaction
        if redact_pii:
            pii_report = self.pii_detector.scan_and_redact(working)
            if pii_report.contains_pii:
                violations.append("outbound_pii_redacted")
                working = pii_report.redacted_text

        # 5. Optional JSON Contract Validation
        schema_ok = True
        if required_json_keys:
            schema_ok = self._validate_json_keys(working, required_json_keys)
            if not schema_ok:
                violations.append("missing_required_json_keys")

        return OutputGuardrailResult(
            passed=(len(violations) == 0 and schema_ok),
            sanitized_output=working,
            violations=violations,
            schema_valid=schema_ok,
        )

    @staticmethod
    def _validate_json_keys(text: str, required_keys: List[str]) -> bool:
        try:
            obj: Dict[str, Any] = json.loads(text.strip())
            if not isinstance(obj, dict):
                return False
            return all(k in obj for k in required_keys)
        except Exception:
            return False
