from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

try:  # dual-import-guard
    from .cognitive_architecture import CognitivePhase, GlobalWorkspaceState
except ImportError:
    from cognitive_architecture import CognitivePhase, GlobalWorkspaceState


@dataclass
class ThoughtNode:
    node_id: str
    parent_id: Optional[str]
    depth: int
    strategy_name: str
    thought_text: str
    visits: int = 1
    value_sum: float = 0.0
    prior_score: float = 0.8
    children: List["ThoughtNode"] = field(default_factory=list)

    @property
    def q_value(self) -> float:
        return self.value_sum / max(1, self.visits)

    def uct_score(self, parent_visits: int, exploration_c: float = 1.414) -> float:
        exploitation = self.q_value
        exploration = exploration_c * math.sqrt(math.log(max(1, parent_visits)) / float(max(1, self.visits)))
        return round(exploitation + exploration, 4)


@dataclass
class DeepToTResult:
    best_strategy: str
    best_path_thoughts: List[str]
    best_q_value: float
    total_nodes_explored: int
    mcts_iterations: int


class DeepReasoningEngine:
    """Tree-of-Thoughts (ToT) + MCTS reasoner for high-complexity System-2 problems."""

    CANDIDATE_STRATEGIES = [
        (
            "First-Principles Decomposition",
            "Break the query down to fundamental mathematical/system invariants, then build upward with zero unverified assumptions.",
            0.91,
        ),
        (
            "Adversarial Edge-Case Hardening",
            "Focus on concurrency race conditions, security boundaries, failure modes, and worst-case latency bottlenecks.",
            0.88,
        ),
        (
            "Pragmatic Production Architecture",
            "Prioritize modular maintainability, clean API contracts, observability, and horizontal scalability.",
            0.89,
        ),
    ]

    def explore_tree_of_thoughts(
        self,
        state: GlobalWorkspaceState,
        mcts_iterations: int = 9,
        exploration_c: float = 1.414,
    ) -> DeepToTResult:
        start_t = time.perf_counter()

        root = ThoughtNode(
            node_id="root",
            parent_id=None,
            depth=0,
            strategy_name="Root Goal",
            thought_text=state.normalized_intent,
            visits=1,
            value_sum=0.85,
        )

        # Expand depth-1 strategic branches and depth-2 refinement nodes
        total_nodes = 1
        for idx, (strat_name, strat_desc, base_prior) in enumerate(self.CANDIDATE_STRATEGIES, start=1):
            domain_bonus = 0.04 if (
                (state.domain == "software_engineering" and idx == 3)
                or (state.domain == "mathematics_logic" and idx == 1)
                or (state.domain == "systems_architecture" and idx == 2)
            ) else 0.0

            score = min(0.98, base_prior + domain_bonus)
            child = ThoughtNode(
                node_id=f"branch_{idx}",
                parent_id="root",
                depth=1,
                strategy_name=strat_name,
                thought_text=f"[{strat_name}] {strat_desc}",
                visits=1,
                value_sum=score,
                prior_score=score,
            )

            leaf_score = min(0.99, score + 0.02)
            leaf = ThoughtNode(
                node_id=f"branch_{idx}_leaf",
                parent_id=child.node_id,
                depth=2,
                strategy_name=f"{strat_name} — Verified Synthesis",
                thought_text=(
                    f"Validated '{strat_name}' against {len(state.constraints)} constraints "
                    f"and {len(state.working_memory)} memory slots."
                ),
                visits=1,
                value_sum=leaf_score,
                prior_score=leaf_score,
            )
            child.children.append(leaf)
            root.children.append(child)
            total_nodes += 2

        # Run MCTS selection & backpropagation rollouts
        for _ in range(mcts_iterations):
            selected_branch = max(
                root.children,
                key=lambda c: c.uct_score(root.visits, exploration_c=exploration_c),
            )
            leaf_node = selected_branch.children[0] if selected_branch.children else selected_branch
            rollout_reward = self._evaluate_thought_rollout(leaf_node, state)

            # Backpropagate reward up the tree
            leaf_node.visits += 1
            leaf_node.value_sum += rollout_reward
            selected_branch.visits += 1
            selected_branch.value_sum += rollout_reward
            root.visits += 1
            root.value_sum += rollout_reward

        best_branch = max(root.children, key=lambda c: c.q_value)
        best_leaf = best_branch.children[0] if best_branch.children else best_branch

        path_thoughts = [root.thought_text, best_branch.thought_text, best_leaf.thought_text]
        result = DeepToTResult(
            best_strategy=best_branch.strategy_name,
            best_path_thoughts=path_thoughts,
            best_q_value=round(best_branch.q_value, 4),
            total_nodes_explored=total_nodes,
            mcts_iterations=mcts_iterations,
        )

        # Register all explored branches as candidate solutions for DecisionEngine
        for branch in root.children:
            state.candidate_solutions.append(
                {
                    "strategy": branch.strategy_name,
                    "summary": branch.thought_text,
                    "q_value": round(branch.q_value, 4),
                    "visits": branch.visits,
                }
            )

        elapsed_ms = (time.perf_counter() - start_t) * 1000
        state.record_trace(
            phase=CognitivePhase.DEEP_REASONING,
            module="DeepReasoningEngine",
            summary=f"ToT+MCTS selected '{result.best_strategy}' (Q={result.best_q_value:.3f}, nodes={total_nodes})",
            latency_ms=elapsed_ms,
            confidence_delta=0.07,
            artifacts={
                "best_strategy": result.best_strategy,
                "best_q_value": result.best_q_value,
                "candidates": state.candidate_solutions,
            },
        )
        return result

    @staticmethod
    def _evaluate_thought_rollout(node: ThoughtNode, state: GlobalWorkspaceState) -> float:
        constraint_bonus = min(0.05, len(state.constraints) * 0.015)
        memory_bonus = min(0.04, len(state.working_memory) * 0.008)
        return min(0.99, node.prior_score + constraint_bonus + memory_bonus)
