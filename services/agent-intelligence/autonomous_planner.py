from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import Dict, FrozenSet, List, Optional, Set, Tuple


@dataclass(frozen=True)
class PlanningOperator:
    name: str
    required_role: str
    preconditions: FrozenSet[str]
    add_effects: FrozenSet[str]
    delete_effects: FrozenSet[str] = field(default_factory=frozenset)
    cost: float = 1.0


@dataclass
class SymbolicPlanResult:
    achievable: bool
    ordered_operators: List[PlanningOperator]
    total_cost: float
    states_explored: int
    final_world_state: Set[str]


class AutonomousGoalPlanner:
    """
    A* state-space symbolic planner with dynamic closed-loop re-planning
    upon unexpected world-state transitions.
    """

    def __init__(self, operators: Optional[List[PlanningOperator]] = None) -> None:
        self.operators = operators or self._default_lumo_operators()

    @staticmethod
    def _default_lumo_operators() -> List[PlanningOperator]:
        return [
            PlanningOperator(
                name="retrieve_domain_context",
                required_role="researcher",
                preconditions=frozenset({"goal_received"}),
                add_effects=frozenset({"context_grounded"}),
                cost=1.0,
            ),
            PlanningOperator(
                name="design_technical_spec",
                required_role="architect",
                preconditions=frozenset({"context_grounded"}),
                add_effects=frozenset({"spec_ready"}),
                cost=1.2,
            ),
            PlanningOperator(
                name="synthesize_and_run_code",
                required_role="coder",
                preconditions=frozenset({"spec_ready"}),
                add_effects=frozenset({"artifact_built", "sandbox_tested"}),
                cost=2.0,
            ),
            PlanningOperator(
                name="repair_failed_sandbox",
                required_role="coder",
                preconditions=frozenset({"sandbox_error_detected"}),
                add_effects=frozenset({"artifact_built", "sandbox_tested"}),
                delete_effects=frozenset({"sandbox_error_detected"}),
                cost=1.5,
            ),
            PlanningOperator(
                name="run_security_and_dlp_scan",
                required_role="security_auditor",
                preconditions=frozenset({"artifact_built"}),
                add_effects=frozenset({"security_cleared"}),
                cost=1.0,
            ),
            PlanningOperator(
                name="verify_final_deliverable",
                required_role="verifier",
                preconditions=frozenset({"sandbox_tested", "security_cleared"}),
                add_effects=frozenset({"goal_verified"}),
                cost=0.8,
            ),
        ]

    def generate_plan_astar(
        self,
        initial_state: Set[str],
        goal_state: Set[str],
        max_expansions: int = 500,
    ) -> SymbolicPlanResult:
        start_frozen = frozenset(initial_state)
        goal_frozen = frozenset(goal_state)

        # Priority queue items: (f_score, g_cost, counter, current_state, action_path)
        counter = 0
        open_heap: List[Tuple[float, float, int, FrozenSet[str], List[PlanningOperator]]] = [
            (self._heuristic(start_frozen, goal_frozen), 0.0, counter, start_frozen, [])
        ]
        best_g: Dict[FrozenSet[str], float] = {start_frozen: 0.0}
        explored = 0

        while open_heap and explored < max_expansions:
            _, g_cost, _, curr_state, path = heapq.heappop(open_heap)
            explored += 1

            if goal_frozen.issubset(curr_state):
                return SymbolicPlanResult(
                    achievable=True,
                    ordered_operators=path,
                    total_cost=round(g_cost, 3),
                    states_explored=explored,
                    final_world_state=set(curr_state),
                )

            for op in self.operators:
                if not op.preconditions.issubset(curr_state):
                    continue
                next_state = (curr_state - op.delete_effects) | op.add_effects
                new_g = g_cost + op.cost

                if new_g < best_g.get(next_state, float("inf")):
                    best_g[next_state] = new_g
                    counter += 1
                    f_score = new_g + self._heuristic(next_state, goal_frozen)
                    heapq.heappush(
                        open_heap,
                        (f_score, new_g, counter, next_state, path + [op]),
                    )

        return SymbolicPlanResult(
            achievable=False,
            ordered_operators=[],
            total_cost=float("inf"),
            states_explored=explored,
            final_world_state=set(initial_state),
        )

    def replan_on_anomaly(
        self,
        current_world_state: Set[str],
        injected_anomaly_predicates: Set[str],
        goal_state: Set[str],
    ) -> SymbolicPlanResult:
        """Dynamically recomputes optimal recovery path from the mutated runtime world state."""
        mutated_state = (set(current_world_state) | set(injected_anomaly_predicates)) - {
            "sandbox_tested",
            "goal_verified",
        }
        return self.generate_plan_astar(mutated_state, goal_state)

    @staticmethod
    def _heuristic(state: FrozenSet[str], goal: FrozenSet[str]) -> float:
        return float(len(goal - state))
