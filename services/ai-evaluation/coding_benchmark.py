from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class CodingBenchmarkProblem:
    problem_id: str
    function_name: str
    prompt_signature: str
    test_assertions: List[str]
    canonical_solution: str


@dataclass
class CodeSampleEvaluation:
    compiled_cleanly: bool
    passed_all_tests: bool
    assertions_passed: int
    total_assertions: int
    cyclomatic_complexity: int
    has_type_annotations: bool
    error_message: str = ""


@dataclass
class CodingBenchmarkReport:
    total_problems: int
    mean_pass_at_1: float
    mean_pass_at_k: float
    k_value: int
    syntax_validity_rate: float
    type_annotation_rate: float
    mean_cyclomatic_complexity: float
    problem_scores: Dict[str, float] = field(default_factory=dict)


class CodingBenchmarkEngine:
    """
    Evaluates code generation models using isolated test assertion execution,
    unbiased Chen et al. pass@k estimation, and AST McCabe Cyclomatic Complexity analysis.
    """

    CODE_FENCE_RE = re.compile(r"```(?:python)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)

    def __init__(self) -> None:
        self.default_problems = self._build_default_problems()

    @staticmethod
    def _build_default_problems() -> List[CodingBenchmarkProblem]:
        return [
            CodingBenchmarkProblem(
                problem_id="LUMO_CODE_01_LRU_EVICT",
                function_name="deduplicate_preserve_order",
                prompt_signature="def deduplicate_preserve_order(items: list[int]) -> list[int]:",
                test_assertions=[
                    "assert deduplicate_preserve_order([3, 1, 2, 1, 3, 4]) == [3, 1, 2, 4]",
                    "assert deduplicate_preserve_order([]) == []",
                    "assert deduplicate_preserve_order([7, 7, 7]) == [7]",
                ],
                canonical_solution=(
                    "def deduplicate_preserve_order(items: list[int]) -> list[int]:\n"
                    "    seen = set()\n"
                    "    out = []\n"
                    "    for x in items:\n"
                    "        if x not in seen:\n"
                    "            seen.add(x)\n"
                    "            out.append(x)\n"
                    "    return out\n"
                ),
            ),
            CodingBenchmarkProblem(
                problem_id="LUMO_CODE_02_BINARY_SEARCH",
                function_name="binary_search_index",
                prompt_signature="def binary_search_index(arr: list[int], target: int) -> int:",
                test_assertions=[
                    "assert binary_search_index([1, 3, 5, 7, 9], 7) == 3",
                    "assert binary_search_index([1, 3, 5, 7, 9], 2) == -1",
                    "assert binary_search_index([], 5) == -1",
                ],
                canonical_solution=(
                    "def binary_search_index(arr: list[int], target: int) -> int:\n"
                    "    lo, hi = 0, len(arr) - 1\n"
                    "    while lo <= hi:\n"
                    "        mid = (lo + hi) // 2\n"
                    "        if arr[mid] == target:\n"
                    "            return mid\n"
                    "        elif arr[mid] < target:\n"
                    "            lo = mid + 1\n"
                    "        else:\n"
                    "            hi = mid - 1\n"
                    "    return -1\n"
                ),
            ),
        ]

    @staticmethod
    def compute_unbiased_pass_at_k(n: int, c: int, k: int) -> float:
        """
        Computes unbiased estimator: pass@k = 1 - comb(n - c, k) / comb(n, k)
        where n = total samples generated, c = correct samples passing all unit tests.
        """
        if n <= 0 or k <= 0:
            return 0.0
        if n - c < k:
            return 1.0
        product = 1.0
        for i in range(n - c + 1, n + 1):
            product *= 1.0 - (float(k) / float(i))
        return round(1.0 - product, 4)

    def evaluate_code_sample(
        self, problem: CodingBenchmarkProblem, raw_completion: str
    ) -> CodeSampleEvaluation:
        code = self._extract_clean_code(raw_completion)

        # 1. AST Parse, Cyclomatic Complexity, and Type Annotation Inspection
        try:
            tree = ast.parse(code)
        except SyntaxError as exc:
            return CodeSampleEvaluation(
                compiled_cleanly=False,
                passed_all_tests=False,
                assertions_passed=0,
                total_assertions=len(problem.test_assertions),
                cyclomatic_complexity=0,
                has_type_annotations=False,
                error_message=f"SyntaxError: {exc.msg} at line {exc.lineno}",
            )

        complexity = self._compute_mccabe_complexity(tree)
        has_types = self._check_type_annotations(tree, problem.function_name)

        # 2. Execute Function Definition + Assertions in Restricted Namespace
        safe_builtins = {
            "len": len, "range": range, "min": min, "max": max, "sum": sum,
            "set": set, "list": list, "dict": dict, "tuple": tuple, "enumerate": enumerate,
            "zip": zip, "abs": abs, "sorted": sorted, "reversed": reversed, "int": int,
            "float": float, "str": str, "bool": bool, "ValueError": ValueError,
        }
        exec_globals: Dict[str, Any] = {"__builtins__": safe_builtins}

        try:
            exec(compile(tree, filename="<lumo_eval>", mode="exec"), exec_globals)
        except Exception as exc:
            return CodeSampleEvaluation(
                compiled_cleanly=True,
                passed_all_tests=False,
                assertions_passed=0,
                total_assertions=len(problem.test_assertions),
                cyclomatic_complexity=complexity,
                has_type_annotations=has_types,
                error_message=f"Runtime definition error: {exc}",
            )

        passed_cnt = 0
        err_msg = ""
        for assertion_stmt in problem.test_assertions:
            try:
                exec(assertion_stmt, exec_globals)
                passed_cnt += 1
            except Exception as exc:
                err_msg = f"Failed '{assertion_stmt}': {exc}"
                break

        all_ok = passed_cnt == len(problem.test_assertions)
        return CodeSampleEvaluation(
            compiled_cleanly=True,
            passed_all_tests=all_ok,
            assertions_passed=passed_cnt,
            total_assertions=len(problem.test_assertions),
            cyclomatic_complexity=complexity,
            has_type_annotations=has_types,
            error_message=err_msg,
        )

    def run_suite(
        self,
        completions_by_problem: Dict[str, List[str]] | None = None,
        k: int = 1,
    ) -> CodingBenchmarkReport:
        problems = self.default_problems
        pass_1_list: List[float] = []
        pass_k_list: List[float] = []
        syntax_flags: List[float] = []
        type_flags: List[float] = []
        complexities: List[int] = []
        prob_scores: Dict[str, float] = {}

        for prob in problems:
            samples = (
                completions_by_problem.get(prob.problem_id, [prob.canonical_solution])
                if completions_by_problem
                else [prob.canonical_solution]
            )
            sample_evals = [self.evaluate_code_sample(prob, s) for s in samples]
            n = len(sample_evals)
            c = sum(1 for e in sample_evals if e.passed_all_tests)

            p1 = self.compute_unbiased_pass_at_k(n, c, 1)
            pk = self.compute_unbiased_pass_at_k(n, c, min(k, n))
            pass_1_list.append(p1)
            pass_k_list.append(pk)
            prob_scores[prob.problem_id] = p1

            for e in sample_evals:
                syntax_flags.append(1.0 if e.compiled_cleanly else 0.0)
                type_flags.append(1.0 if e.has_type_annotations else 0.0)
                if e.cyclomatic_complexity > 0:
                    complexities.append(e.cyclomatic_complexity)

        return CodingBenchmarkReport(
            total_problems=len(problems),
            mean_pass_at_1=round(sum(pass_1_list) / float(max(1, len(pass_1_list))), 4),
            mean_pass_at_k=round(sum(pass_k_list) / float(max(1, len(pass_k_list))), 4),
            k_value=k,
            syntax_validity_rate=round(sum(syntax_flags) / float(max(1, len(syntax_flags))), 4),
            type_annotation_rate=round(sum(type_flags) / float(max(1, len(type_flags))), 4),
            mean_cyclomatic_complexity=round(
                sum(complexities) / float(max(1, len(complexities))), 2
            ),
            problem_scores=prob_scores,
        )

    def _extract_clean_code(self, raw_text: str) -> str:
        match = self.CODE_FENCE_RE.search(raw_text)
        return match.group(1).strip() if match else raw_text.strip()

    @staticmethod
    def _compute_mccabe_complexity(tree: ast.AST) -> int:
        branch_nodes = (
            ast.If, ast.For, ast.AsyncFor, ast.While, ast.And, ast.Or,
            ast.ExceptHandler, ast.IfExp, ast.comprehension,
        )
        complexity = 1
        for node in ast.walk(tree):
            if isinstance(node, branch_nodes):
                complexity += 1
        return complexity

    @staticmethod
    def _check_type_annotations(tree: ast.AST, func_name: str) -> bool:
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == func_name:
                has_return = node.returns is not None
                has_args = all(arg.annotation is not None for arg in node.args.args)
                return has_return and has_args
        return False
