from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

try:  # dual-import-guard
    from .episodic_memory import EpisodicMemoryStore
except ImportError:
    from episodic_memory import EpisodicMemoryStore


@dataclass
class ProceduralSkill:
    skill_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    tenant_id: str = ""
    name: str = ""
    trigger_pattern: str = ""
    preconditions: List[str] = field(default_factory=list)
    ordered_steps: List[str] = field(default_factory=list)
    required_tools: List[str] = field(default_factory=list)
    alpha_successes: float = 2.0  # Bayesian Beta(alpha, beta) prior
    beta_failures: float = 1.0
    total_executions: int = 0
    ema_latency_ms: float = 250.0
    embedding: List[float] = field(default_factory=list)
    updated_at_ts: float = field(default_factory=time.time)

    @property
    def bayesian_reliability(self) -> float:
        """Posterior mean of Beta(alpha, beta) distribution."""
        return round(self.alpha_successes / (self.alpha_successes + self.beta_failures), 4)


class ProceduralMemoryStore:
    """
    Stores reusable procedural workflows, tool recipes, and learned problem-solving playbooks,
    updating their reliability via Bayesian Beta-Bernoulli reinforcement.
    """

    def __init__(self, embedding_dim: int = 64) -> None:
        self.embedding_dim = embedding_dim
        self._skills: Dict[str, ProceduralSkill] = {}
        self._seed_core_playbooks()

    def _seed_core_playbooks(self) -> None:
        defaults = [
            (
                "Full-Stack FastAPI + Next.js Feature Workflow",
                "implement API endpoint, database repository, Pydantic schema, and Next.js UI",
                ["PostgreSQL async session available", "TenantRepository inherited"],
                [
                    "Define strict Pydantic v2 Request/Response schemas",
                    "Implement TenantRepository subclass with tenant_id filtering",
                    "Create service orchestration layer with error handling",
                    "Mount FastAPI router and connect Next.js TypeScript client",
                ],
                ["python_sandbox", "library_rag"],
            ),
            (
                "Production Bug Root-Cause & AST Verification Playbook",
                "debug error, fix exception, verify syntax, and run unit test",
                ["Stack trace or source snippet provided"],
                [
                    "Isolate failing module and inspect AST / type contracts",
                    "Reproduce failure mode in isolated code sandbox",
                    "Apply minimal deterministic fix and verify zero regressions",
                ],
                ["python_sandbox", "calculator"],
            ),
        ]
        for name, trigger, pre, steps, tools in defaults:
            self.register_skill(
                tenant_id="global",
                name=name,
                trigger_pattern=trigger,
                preconditions=pre,
                ordered_steps=steps,
                required_tools=tools,
            )

    def register_skill(
        self,
        tenant_id: str,
        name: str,
        trigger_pattern: str,
        preconditions: List[str],
        ordered_steps: List[str],
        required_tools: Optional[List[str]] = None,
    ) -> ProceduralSkill:
        vec = EpisodicMemoryStore.compute_text_embedding(
            f"{name} {trigger_pattern} {' '.join(ordered_steps)}", self.embedding_dim
        )
        skill = ProceduralSkill(
            tenant_id=tenant_id,
            name=name.strip(),
            trigger_pattern=trigger_pattern.strip(),
            preconditions=preconditions,
            ordered_steps=ordered_steps,
            required_tools=required_tools or [],
            embedding=vec,
        )
        self._skills[skill.skill_id] = skill
        return skill

    def record_execution_feedback(
        self, skill_id: str, succeeded: bool, latency_ms: float
    ) -> Optional[ProceduralSkill]:
        skill = self._skills.get(skill_id)
        if skill is None:
            return None

        skill.total_executions += 1
        if succeeded:
            skill.alpha_successes += 1.0
        else:
            skill.beta_failures += 1.0

        # Exponential Moving Average (EMA) for execution latency
        skill.ema_latency_ms = round(0.80 * skill.ema_latency_ms + 0.20 * latency_ms, 2)
        skill.updated_at_ts = time.time()
        return skill

    def match_skills(
        self, tenant_id: str, task_query: str, top_k: int = 3
    ) -> List[Tuple[ProceduralSkill, float]]:
        q_vec = EpisodicMemoryStore.compute_text_embedding(task_query, self.embedding_dim)
        candidates: List[Tuple[ProceduralSkill, float]] = []

        for skill in self._skills.values():
            if skill.tenant_id not in ("global", tenant_id):
                continue
            sim = EpisodicMemoryStore.cosine_similarity(q_vec, skill.embedding)
            reliability = skill.bayesian_reliability
            utility_score = round(0.65 * sim + 0.35 * reliability, 4)
            candidates.append((skill, utility_score))

        candidates.sort(key=lambda x: x[1], reverse=True)
        return candidates[:top_k]
