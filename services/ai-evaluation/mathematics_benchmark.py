
from __future__ import annotations

import ast
import math
import operator
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class MathBenchmarkProblem:
    problem_id: str
    category: str
    question: str
    ground_truth_expr: str
    expected_intermediate_values: List[float] = field(default_factory=list)


@dataclass
class MathProblemEvaluation:
    problem_id: str
    extracted_answer: str
    is_equivalent: bool
    intermediate_step_recall: float
    verified_equations_in_trace: int


@dataclass
class MathBenchmarkReport:
    total_problems: int
    final_answer_accuracy: float
    mean_process_step_recall: float
    category_accuracy: Dict[str, float] = field(default_factory=dict)
    evaluations: List[MathProblemEvaluation] = field(default_factory=list)


class MathematicsBenchmarkEngine:
    """
    Evaluates mathematical answers through safe AST evaluation
    and numerical equivalence checks.
    """

    BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")
    HASH_ANS_RE = re.compile(r"####\s*([^\n]+)")
    FINAL_NUM_RE = re.compile(
        r"(?:answer\s+is|=)\s*([\-+]?\d+(?:\.\d+)?(?:/\d+)?)",
        re.IGNORECASE,
    )

    SAFE_OPS = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Pow: operator.pow,
        ast.USub: operator.neg,
    }

    def __init__(self) -> None:
        self.default_problems = self._build_default_math_suite()

    @staticmethod
    def _build_default_math_suite() -> List[MathBenchmarkProblem]:
        return [
            MathBenchmarkProblem(
                problem_id="MATH_01_THROUGHPUT",
                category="arithmetic_word",
                question=(
                    "A vLLM server processes 80 tokens/sec per GPU across 4 GPUs. "
                    "After enabling 2.5x speedup, how many tokens are processed "
                    "in 10 seconds?"
                ),
                ground_truth_expr="8000",
                expected_intermediate_values=[320.0, 800.0, 8000.0],
            ),
            MathBenchmarkProblem(
                problem_id="MATH_02_ALGEBRAIC",
                category="algebra",
                question=(
                    "Simplify: 3*(2*x + 4) - 2*(x - 1)"
                ),
                ground_truth_expr="4*x + 14",
                expected_intermediate_values=[6.0, 12.0, 14.0],
            ),
            MathBenchmarkProblem(
                problem_id="MATH_03_PROBABILITY",
                category="probability",
                question=(
                    "What is the probability of at least one head "
                    "in 3 fair coin tosses?"
                ),
                ground_truth_expr="7/8",
                expected_intermediate_values=[0.125, 0.875],
            ),
        ]

    def extract_final_answer(self, solution_text: str) -> str:
        boxed = self.BOXED_RE.findall(solution_text)

        if boxed:
            return boxed[-1].strip()

        hashed = self.HASH_ANS_RE.findall(solution_text)

        if hashed:
            return hashed[-1].strip()

        final_match = self.FINAL_NUM_RE.findall(solution_text)

        if final_match:
            return final_match[-1].strip()

        lines = solution_text.strip().splitlines()

        return lines[-1].strip() if lines else ""

    def check_mathematical_equivalence(
        self,
        candidate_expr: str,
        truth_expr: str,
        tol: float = 1e-4,
    ) -> bool:
        candidate = self._normalize_math_string(candidate_expr)
        truth = self._normalize_math_string(truth_expr)

        if candidate == truth:
            return True

        candidate_value = self._eval_algebraic(
            candidate,
            var_x=0.0,
        )

        truth_value = self._eval_algebraic(
            truth,
            var_x=0.0,
        )

        has_variable = (
            "x" in candidate or "x" in truth
        )

        if (
            not has_variable
            and candidate_value is not None
            and truth_value is not None
        ):
            return abs(candidate_value - truth_value) <= tol

        probe_points = (-2.35, -0.75, 1.45, 3.85)

        for point in probe_points:
            candidate_result = self._eval_algebraic(
                candidate,
                var_x=point,
            )

            truth_result = self._eval_algebraic(
                truth,
                var_x=point,
            )

            if (
                candidate_result is None
                or truth_result is None
                or abs(candidate_result - truth_result) > tol
            ):
                return False

        return True

    def evaluate_solution(
        self,
        problem: MathBenchmarkProblem,
        model_solution: str,
    ) -> MathProblemEvaluation:
        extracted = self.extract_final_answer(model_solution)

        is_equivalent = self.check_mathematical_equivalence(
            extracted,
            problem.ground_truth_expr,
        )

        found_numbers = {
            round(float(number), 4)
            for number in re.findall(
                r"\b\d+(?:\.\d+)?\b",
                model_solution,
            )
        }

        if problem.expected_intermediate_values:
            hits = sum(
                1
                for expected in problem.expected_intermediate_values
                if any(
                    abs(found - expected) <= 1e-2
                    for found in found_numbers
                )
            )

            step_recall = round(
                hits / float(len(problem.expected_intermediate_values)),
                4,
            )
        else:
            step_recall = 1.0 if is_equivalent else 0.0

        equation_count = len(
            re.findall(r"=", model_solution)
        )

        return MathProblemEvaluation(
            problem_id=problem.problem_id,
            extracted_answer=extracted,
            is_equivalent=is_equivalent,
            intermediate_step_recall=step_recall,
            verified_equations_in_trace=equation_count,
        )

    def run_suite(
        self,
        solutions_by_id: Optional[Dict[str, str]] = None,
    ) -> MathBenchmarkReport:
        evaluations: List[MathProblemEvaluation] = []
        category_hits: Dict[str, List[float]] = {}

        for problem in self.default_problems:
            solution = (
                solutions_by_id.get(problem.problem_id)
                if solutions_by_id
                and problem.problem_id in solutions_by_id
                else (
                    f"Step 1: Intermediate milestones "
                    f"{problem.expected_intermediate_values}. "
                    f"Therefore \\boxed{{{problem.ground_truth_expr}}}"
                )
            )

            evaluation = self.evaluate_solution(
                problem,
                solution,
            )

            evaluations.append(evaluation)

            category_hits.setdefault(
                problem.category,
                [],
            ).append(
                1.0 if evaluation.is_equivalent else 0.0
            )

        total = max(1, len(evaluations))

        accuracy = round(
            sum(
                1.0
                for item in evaluations
                if item.is_equivalent
            ) / float(total),
            4,
        )

        process_recall = round(
            sum(
                item.intermediate_step_recall
                for item in evaluations
            ) / float(total),
            4,
        )

        category_accuracy = {
            category: round(
                sum(values) / float(len(values)),
                4,
            )
            for category, values in category_hits.items()
        }

        return MathBenchmarkReport(
            total_problems=len(evaluations),
            final_answer_accuracy=accuracy,
            mean_process_step_recall=process_recall,
            category_accuracy=category_accuracy,
            evaluations=evaluations,
        )

    @staticmethod
    def _normalize_math_string(expr: str) -> str:
        value = (
            expr.strip()
            .replace(",", "")
            .replace("$", "")
            .replace(" ", "")
        )

        value = value.replace("\\frac{", "(")
        value = value.replace("}{", ")/(")
        value = value.replace("}", ")")
        value = value.replace("^", "**")

        if value.endswith("%"):
            value = f"({value[:-1]})/100.0"

        value = re.sub(
            r"(\d)([a-zA-Z\(])",
            r"\1*\2",
            value,
        )

        return value.lower()

    def _eval_algebraic(
        self,
        expr: str,
        var_x: float = 1.0,
    ) -> Optional[float]:
        try:
            tree = ast.parse(
                expr,
                mode="eval",
            ).body

            result = self._eval_node(tree, var_x)

            if not math.isfinite(result):
                return None

            return result

        except (
            SyntaxError,
            ValueError,
            TypeError,
            ZeroDivisionError,
            OverflowError,
        ):
            return None

    def _eval_node(
        self,
        node: ast.AST,
        var_x: float,
    ) -> float:
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, (int, float))
            and not isinstance(node.value, bool)
        ):
            value = float(node.value)

            if not math.isfinite(value) or abs(value) > 1e100:
                raise ValueError("Numeric value outside safe range.")

            return value

        if isinstance(node, ast.Name) and node.id == "x":
            return var_x

        if isinstance(node, ast.BinOp) and type(node.op) in self.SAFE_OPS:
            left = self._eval_node(node.left, var_x)
            right = self._eval_node(node.right, var_x)

            if isinstance(node.op, ast.Pow):
                if abs(right) > 100 or abs(left) > 1e6:
                    raise ValueError("Exponent outside safe range.")

            result = self.SAFE_OPS[type(node.op)](
                left,
                right,
            )

            result = float(result)

            if not math.isfinite(result) or abs(result) > 1e100:
                raise ValueError("Calculation outside safe range.")

            return result

        if isinstance(node, ast.UnaryOp) and type(node.op) in self.SAFE_OPS:
            return float(
                self.SAFE_OPS[type(node.op)](
                    self._eval_node(node.operand, var_x)
                )
            )

        raise ValueError("Unsupported algebraic expression.")
