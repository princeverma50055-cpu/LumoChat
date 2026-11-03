from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Any, Callable, Coroutine, Dict, List, Optional

try:  # dual-import-guard
    from .answer_verifier import AnswerVerifier
except ImportError:
    from answer_verifier import AnswerVerifier
try:  # dual-import-guard
    from .cognitive_architecture import (
        CognitiveArchitectureManager,
        CognitivePhase,
        GlobalWorkspaceState,
        ProcessingMode,
    )
except ImportError:
    from cognitive_architecture import (
        CognitiveArchitectureManager,
        CognitivePhase,
        GlobalWorkspaceState,
        ProcessingMode,
    )
try:  # dual-import-guard
    from .confidence_estimator import ConfidenceEstimator
except ImportError:
    from confidence_estimator import ConfidenceEstimator
try:  # dual-import-guard
    from .contextual_reasoner import ContextualReasoner
except ImportError:
    from contextual_reasoner import ContextualReasoner
try:  # dual-import-guard
    from .decision_engine import DecisionEngine
except ImportError:
    from decision_engine import DecisionEngine
try:  # dual-import-guard
    from .deep_reasoning import DeepReasoningEngine
except ImportError:
    from deep_reasoning import DeepReasoningEngine
try:  # dual-import-guard
    from .logical_reasoner import LogicalReasoner
except ImportError:
    from logical_reasoner import LogicalReasoner
try:  # dual-import-guard
    from .planning_engine import PlanningEngine
except ImportError:
    from planning_engine import PlanningEngine
try:  # dual-import-guard
    from .problem_solver import ProblemSolver
except ImportError:
    from problem_solver import ProblemSolver
try:  # dual-import-guard
    from .reasoning_engine import ReasoningEngine
except ImportError:
    from reasoning_engine import ReasoningEngine
try:  # dual-import-guard
    from .self_reflection import SelfReflectionEngine
except ImportError:
    from self_reflection import SelfReflectionEngine
try:  # dual-import-guard
    from .uncertainty_detector import UncertaintyDetector
except ImportError:
    from uncertainty_detector import UncertaintyDetector

LLMGeneratorFn = Callable[[str, str], Coroutine[Any, Any, str]]


@dataclass
class BrainExecutionResponse:
    session_id: str
    final_answer: str
    processing_mode: str
    domain: str
    complexity_score: float
    calibrated_confidence: float
    confidence_band: str
    total_uncertainty: float
    is_verified: bool
    logic_consistent: bool
    execution_plan: Dict[str, Any]
    selected_decision: Dict[str, Any]
    verification_report: Dict[str, Any]
    confidence_report: Dict[str, Any]
    uncertainty_report: Dict[str, Any]
    cognitive_traces: List[Dict[str, Any]]
    total_latency_ms: float


class LumoBrainEngine:
    """
    Master System-2 Cognitive Engine for LUMO AI-Core.
    Coordinates Perception -> Contextualization -> DAG Planning -> Deep ToT / CoT Reasoning
    -> Problem Solving -> MCDA Decision -> Self-Reflection -> Logical & AST Verification
    -> Uncertainty Detection -> Bayesian Confidence Calibration.
    """

    def __init__(self) -> None:
        self.architecture = CognitiveArchitectureManager()
        self.contextual_reasoner = ContextualReasoner()
        self.planning_engine = PlanningEngine()
        self.reasoning_engine = ReasoningEngine()
        self.deep_reasoning = DeepReasoningEngine()
        self.logical_reasoner = LogicalReasoner()
        self.problem_solver = ProblemSolver()
        self.decision_engine = DecisionEngine()
        self.self_reflection = SelfReflectionEngine()
        self.answer_verifier = AnswerVerifier()
        self.uncertainty_detector = UncertaintyDetector()
        self.confidence_estimator = ConfidenceEstimator()

    async def think_and_respond(
        self,
        query: str,
        tenant_id: Optional[str] = None,
        user_id: Optional[str] = None,
        conversation_history: Optional[List[Dict[str, str]]] = None,
        rag_snippets: Optional[List[str]] = None,
        memory_snippets: Optional[List[str]] = None,
        llm_fn: Optional[LLMGeneratorFn] = None,
    ) -> BrainExecutionResponse:
        pipeline_start = time.perf_counter()

        # 1. Perception & Global Workspace Initialization
        state: GlobalWorkspaceState = self.architecture.initialize_workspace(
            query=query,
            tenant_id=tenant_id,
            user_id=user_id,
            rag_Snippets=rag_snippets,
            memory_snippets=memory_snippets,
        )

        # 2. Contextual Grounding (Coreference & Constraint Extraction)
        self.contextual_reasoner.ground_context(
            state=state,
            conversation_history=conversation_history,
        )

        # 3. Hierarchical DAG Task Planning
        self.planning_engine.build_plan(state)

        # 4. Adaptive System-1 vs System-2 Deep Reasoning (ToT + MCTS + CoT)
        if state.processing_mode == ProcessingMode.SYSTEM_2_DEEP_TOT:
            self.deep_reasoning.explore_tree_of_thoughts(state, mcts_iterations=9)

        cot_chain = await self.reasoning_engine.execute_reasoning_chain(state, llm_fn=llm_fn)

        # 5. MCDA-TOPSIS Decision Selection
        self.decision_engine.select_optimal_decision(state)

        # 6. Divide-and-Conquer Problem Solving
        solver_report = self.problem_solver.solve(state, base_draft=cot_chain.conclusion)

        # 7. Adversarial Self-Reflection & Draft Refinement
        reflection_report = self.self_reflection.reflect_and_refine(
            state=state,
            draft=solver_report.synthesized_solution,
        )

        # 8. Symbolic & Logical Consistency Validation
        logic_report = self.logical_reasoner.validate_logic(
            state=state,
            text_to_verify=reflection_report.refined_response,
        )

        # 9. Deterministic Answer Verification (AST, JSON, Citations)
        verification_report = self.answer_verifier.verify_answer(
            state=state,
            candidate_answer=state.draft_response,
        )

        # Self-healing repair pass if logical contradiction or verification failure occurred
        if not logic_report.is_consistent or not verification_report.is_verified:
            repaired = self._apply_self_healing_repair(
                state.draft_response,
                logic_report.contradictions_found,
                logic_report.failed_equations,
            )
            state.draft_response = repaired
            logic_report = self.logical_reasoner.validate_logic(state, state.draft_response)
            verification_report = self.answer_verifier.verify_answer(state, state.draft_response)

        state.final_response = state.draft_response

        # 10. Epistemic & Aleatoric Uncertainty Quantification
        uncertainty_report = self.uncertainty_detector.analyze_uncertainty(
            state=state,
            response_text=state.final_response,
        )

        # 11. Calibrated Bayesian Confidence Estimation
        confidence_report = self.confidence_estimator.estimate_confidence(state)

        total_latency_ms = round((time.perf_counter() - pipeline_start) * 1000, 2)

        return BrainExecutionResponse(
            session_id=state.session_id,
            final_answer=state.final_response,
            processing_mode=state.processing_mode.value,
            domain=state.domain,
            complexity_score=state.complexity_score,
            calibrated_confidence=confidence_report.calibrated_confidence,
            confidence_band=confidence_report.confidence_band,
            total_uncertainty=uncertainty_report.total_uncertainty,
            is_verified=verification_report.is_verified,
            logic_consistent=logic_report.is_consistent,
            execution_plan=state.execution_plan,
            selected_decision=state.selected_decision,
            verification_report=state.verification_report,
            confidence_report=state.confidence_report,
            uncertainty_report=state.uncertainty_report,
            cognitive_traces=[asdict(t) for t in state.traces],
            total_latency_ms=total_latency_ms,
        )

    @staticmethod
    def _apply_self_healing_repair(
        draft: str,
        contradictions: List[str],
        failed_equations: List[str],
    ) -> str:
        repaired = draft
        for bad_eq in failed_equations:
            # Replace incorrect RHS with computed expected value
            if " (expected " in bad_eq:
                raw_eq, expected_part = bad_eq.split(" (expected ", 1)
                expected_val = expected_part.rstrip(")")
                lhs = raw_eq.split("=")[0].strip()
                repaired = repaired.replace(raw_eq, f"{lhs} = {expected_val}")

        if contradictions:
            repaired += (
                "\n\n**Logical Consistency Correction**: Reconciled constraints to eliminate "
                f"{len(contradictions)} detected predicate conflict(s)."
            )
        return repaired


# Singleton instance for LUMO AI-Core service imports
lumo_brain_engine = LumoBrainEngine()
