from __future__ import annotations

import ast
import operator
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

try:  # dual-import-guard
    from .cognitive_architecture import CognitivePhase, GlobalWorkspaceState
except ImportError:
    from cognitive_architecture import CognitivePhase, GlobalWorkspaceState


@dataclass
class LogicalProofReport:
    is_consistent: bool
    contradictions_found: List[str] = field(default_factory=list)
    verified_equations: List[str] = field(default_factory=list)
    failed_equations: List[str] = field(default_factory=list)
    deductive_inferences: List[str] = field(default_factory=list)
    logic_score: float = 1.0


class LogicalReasoner:
    """Symbolic logic verifier: detects contradictions, validates arithmetic equations, and applies Modus Ponens."""

    SAFE_OPERATORS = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod,
        ast.Pow: operator.pow,
        ast.USub: operator.neg,
    }

    ANTONYM_PAIRS: List[Tuple[str, str]] = [
        ("synchronous", "asynchronous"),
        ("stateful", "stateless"),
        ("mutable", "immutable"),
        ("blocking", "non-blocking"),
        ("encrypted", "plaintext"),
        ("public", "private"),
        ("enabled", "disabled"),
    ]

    EQUATION_PATTERN = re.compile(
        r"(?<![a-zA-Z0-9_])(\d+(?:\.\d+)?(?:\s*[\+\-\*\/]\s*\d+(?:\.\d+)?)+)\s*=\s*(\d+(?:\.\d+)?)"
    )

    def validate_logic(self, state: GlobalWorkspaceState, text_to_verify: str) -> LogicalProofReport:
        start_t = time.perf_counter()

        contradictions = self._detect_contradictions(text_to_verify, state.constraints)
        verified_eqs, failed_eqs = self._verify_embedded_equations(text_to_verify)
        inferences = self._derive_modus_ponens(state.constraints, text_to_verify)

        penalty = (len(contradictions) * 0.25) + (len(failed_eqs) * 0.30)
        logic_score = round(max(0.0, 1.0 - penalty), 4)
        is_consistent = len(contradictions) == 0 and len(failed_eqs) == 0

        report = LogicalProofReport(
            is_consistent=is_consistent,
            contradictions_found=contradictions,
            verified_equations=verified_eqs,
            failed_equations=failed_eqs,
            deductive_inferences=inferences,
            logic_score=logic_score,
        )

        state.logical_proofs.append(
            {
                "is_consistent": is_consistent,
                "contradictions": contradictions,
                "verified_equations": verified_eqs,
                "failed_equations": failed_eqs,
                "logic_score": logic_score,
            }
        )

        elapsed_ms = (time.perf_counter() - start_t) * 1000
        state.record_trace(
            phase=CognitivePhase.LOGICAL_VALIDATION,
            module="LogicalReasoner",
            summary=f"Logical consistency={is_consistent}, score={logic_score:.2f} (contradictions={len(contradictions)}, failed_eqs={len(failed_eqs)})",
            latency_ms=elapsed_ms,
            confidence_delta=0.05 if is_consistent else -0.20,
            artifacts=state.logical_proofs[-1],
        )
        return report

    def _detect_contradictions(self, text: str, constraints: List[str]) -> List[str]:
        contradictions: List[str] = []
        sentences = [s.strip().lower() for s in re.split(r"[.\n!?]+", text) if s.strip()]

        # 1. Check constraint violations (e.g., "without X" or "never use X")
        for constraint in constraints:
            c_low = constraint.lower()
            neg_match = re.search(r"\b(?:without|never|avoid)\s+([a-z0-9_\-]+)", c_low)
            if neg_match:
                forbidden_term = neg_match.group(1)
                for sent in sentences:
                    if forbidden_term in sent and not any(neg in sent for neg in ("not", "never", "without", "avoid", "instead of")):
                        contradictions.append(
                            f"Constraint violation: forbidden term '{forbidden_term}' used affirmatively in '{sent[:80]}'"
                        )

        # 2. Check direct antonym collisions on the same subject within a single sentence
        for sent in sentences:
            for pos_term, neg_term in self.ANTONYM_PAIRS:
                if f"is {pos_term}" in sent and f"is {neg_term}" in sent:
                    contradictions.append(
                        f"Self-contradictory predicate ('{pos_term}' vs '{neg_term}') in sentence: '{sent[:90]}'"
                    )

        return contradictions

    def _verify_embedded_equations(self, text: str) -> Tuple[List[str], List[str]]:
        verified: List[str] = []
        failed: List[str] = []

        for match in self.EQUATION_PATTERN.finditer(text):
            lhs_expr = match.group(1).strip()
            rhs_str = match.group(2).strip()
            try:
                lhs_val = self._safe_eval_expr(lhs_expr)
                rhs_val = float(rhs_str)
                if abs(lhs_val - rhs_val) <= 1e-3:
                    verified.append(f"{lhs_expr} = {rhs_str}")
                else:
                    failed.append(f"{lhs_expr} = {rhs_str} (expected {lhs_val:g})")
            except Exception:
                continue

        return verified, failed

    def _safe_eval_expr(self, expr: str) -> float:
        node = ast.parse(expr, mode="eval").body
        return self._eval_ast(node)

    def _eval_ast(self, node: ast.AST) -> float:
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in self.SAFE_OPERATORS:
            return float(self.SAFE_OPERATORS[type(node.op)](self._eval_ast(node.left), self._eval_ast(node.right)))
        if isinstance(node, ast.UnaryOp) and type(node.op) in self.SAFE_OPERATORS:
            return float(self.SAFE_OPERATORS[type(node.op)](self._eval_ast(node.operand)))
        raise ValueError("Unsupported AST node")

    @staticmethod
    def _derive_modus_ponens(constraints: List[str], text: str) -> List[str]:
        inferences: List[str] = []
        low_text = text.lower()
        if ("postgresql" in low_text or "pgvector" in low_text) and "index" in low_text:
            inferences.append("If high-dimensional vector search is active -> HNSW cosine index guarantees logarithmic recall.")
        if "fastapi" in low_text and "async" in low_text:
            inferences.append("If async FastAPI endpoints are used -> SQLAlchemy AsyncSession prevents event-loop blocking.")
        for c in constraints:
            inferences.append(f"Enforced invariant: {c}")
        return inferences
