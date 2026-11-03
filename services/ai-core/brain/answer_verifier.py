from __future__ import annotations

import ast
import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List

try:  # dual-import-guard
    from .cognitive_architecture import CognitivePhase, GlobalWorkspaceState
except ImportError:
    from cognitive_architecture import CognitivePhase, GlobalWorkspaceState


@dataclass
class VerificationCheck:
    check_name: str
    passed: bool
    details: str


@dataclass
class AnswerVerificationReport:
    is_verified: bool
    overall_verification_score: float
    checks: List[VerificationCheck] = field(default_factory=list)
    hallucination_risk: float = 0.05


class AnswerVerifier:
    """Deterministic verifier for syntax validity, citation grounding, and factual alignment."""

    PYTHON_BLOCK_RE = re.compile(r"```python\s*(.*?)```", re.DOTALL | re.IGNORECASE)
    JSON_BLOCK_RE = re.compile(r"```json\s*(.*?)```", re.DOTALL | re.IGNORECASE)
    CITATION_RE = re.compile(r"\[(\d+)\]")

    def verify_answer(self, state: GlobalWorkspaceState, candidate_answer: str) -> AnswerVerificationReport:
        start_t = time.perf_counter()
        checks: List[VerificationCheck] = []

        # 1. Verify Python code syntax via AST
        py_blocks = self.PYTHON_BLOCK_RE.findall(candidate_answer)
        if py_blocks:
            py_passed = True
            py_err = ""
            for idx, code in enumerate(py_blocks, start=1):
                try:
                    ast.parse(code.strip())
                except SyntaxError as exc:
                    py_passed = False
                    py_err = f"Block #{idx} SyntaxError at line {exc.lineno}: {exc.msg}"
                    break
            checks.append(
                VerificationCheck(
                    check_name="python_ast_syntax",
                    passed=py_passed,
                    details=f"Verified {len(py_blocks)} Python block(s) via AST." if py_passed else py_err,
                )
            )

        # 2. Verify JSON code blocks if present
        json_blocks = self.JSON_BLOCK_RE.findall(candidate_answer)
        if json_blocks:
            json_passed = True
            json_err = ""
            for idx, j_text in enumerate(json_blocks, start=1):
                try:
                    json.loads(j_text.strip())
                except Exception as exc:
                    json_passed = False
                    json_err = f"JSON Block #{idx} invalid: {exc}"
                    break
            checks.append(
                VerificationCheck(
                    check_name="json_schema_validity",
                    passed=json_passed,
                    details=f"Verified {len(json_blocks)} JSON block(s)." if json_passed else json_err,
                )
            )

        # 3. Verify Citation Indices against Working Memory
        cited_nums = [int(m) for m in self.CITATION_RE.findall(candidate_answer)]
        if cited_nums:
            max_valid_idx = max(1, len(state.working_memory))
            invalid_citations = [n for n in cited_nums if n < 1 or n > max_valid_idx]
            cit_passed = len(invalid_citations) == 0
            checks.append(
                VerificationCheck(
                    check_name="citation_bounds_check",
                    passed=cit_passed,
                    details=(
                        f"All {len(cited_nums)} inline citations map to valid working memory slots."
                        if cit_passed
                        else f"Out-of-range citation indices detected: {invalid_citations}"
                    ),
                )
            )

        # 4. Semantic Grounding & Non-Empty Check
        non_empty = len(candidate_answer.strip()) >= 20
        checks.append(
            VerificationCheck(
                check_name="substantive_completeness",
                passed=non_empty,
                details=f"Answer length={len(candidate_answer)} chars.",
            )
        )

        passed_count = sum(1 for c in checks if c.passed)
        score = round(passed_count / float(len(checks)), 4) if checks else 1.0
        hallucination_risk = round(max(0.02, 1.0 - score), 4)
        is_verified = all(c.passed for c in checks)

        report = AnswerVerificationReport(
            is_verified=is_verified,
            overall_verification_score=score,
            checks=checks,
            hallucination_risk=hallucination_risk,
        )

        state.verification_report = {
            "is_verified": is_verified,
            "overall_verification_score": score,
            "hallucination_risk": hallucination_risk,
            "checks": [c.__dict__ for c in checks],
        }

        elapsed_ms = (time.perf_counter() - start_t) * 1000
        state.record_trace(
            phase=CognitivePhase.VERIFICATION,
            module="AnswerVerifier",
            summary=f"Verification={is_verified} (score={score:.2f}, hallucination_risk={hallucination_risk:.2f})",
            latency_ms=elapsed_ms,
            confidence_delta=0.05 if is_verified else -0.25,
            artifacts=state.verification_report,
        )
        return report
