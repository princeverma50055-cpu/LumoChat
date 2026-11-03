from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

try:  # dual-import-guard
    from .agent_communication import AgentCommunicationBus, Performative
except ImportError:
    from agent_communication import AgentCommunicationBus, Performative
try:  # dual-import-guard
    from .task_decomposer import AtomicSubTask
except ImportError:
    from task_decomposer import AtomicSubTask


@dataclass
class SpecialistAgentProfile:
    agent_id: str
    role: str  # "researcher", "architect", "coder", "security_auditor", "verifier"
    supported_tools: List[str]
    reliability_score: float = 0.92
    active_load: int = 0
    max_concurrency: int = 4
    mean_latency_ms: float = 220.0


@dataclass
class ContractNetBid:
    agent_id: str
    task_id: str
    capability_match: float
    reliability_score: float
    load_headroom: float
    utility_score: float


@dataclass
class ConsensusResolution:
    winning_proposal_id: str
    winning_content: str
    borda_scores: Dict[str, float]
    consensus_agreement_ratio: float


class MultiAgentCoordinator:
    """
    Coordinates a swarm of specialized LUMO agents using the Contract-Net Protocol (CNP)
    for task allocation and Weighted Borda Count voting for multi-agent consensus.
    """

    def __init__(self, comm_bus: Optional[AgentCommunicationBus] = None) -> None:
        self.comm_bus = comm_bus or AgentCommunicationBus()
        self.agents: Dict[str, SpecialistAgentProfile] = {}
        self._seed_default_swarm()

    def _seed_default_swarm(self) -> None:
        defaults = [
            SpecialistAgentProfile(
                agent_id="agent_researcher_01",
                role="researcher",
                supported_tools=["library_rag", "web_search", "memory_recall"],
                reliability_score=0.94,
                mean_latency_ms=180.0,
            ),
            SpecialistAgentProfile(
                agent_id="agent_architect_01",
                role="architect",
                supported_tools=["memory_recall", "library_rag"],
                reliability_score=0.95,
                mean_latency_ms=210.0,
            ),
            SpecialistAgentProfile(
                agent_id="agent_coder_01",
                role="coder",
                supported_tools=["python_sandbox", "calculator"],
                reliability_score=0.93,
                mean_latency_ms=290.0,
            ),
            SpecialistAgentProfile(
                agent_id="agent_sec_auditor_01",
                role="security_auditor",
                supported_tools=["security_scanner"],
                reliability_score=0.97,
                mean_latency_ms=150.0,
            ),
            SpecialistAgentProfile(
                agent_id="agent_verifier_01",
                role="verifier",
                supported_tools=["python_sandbox", "calculator"],
                reliability_score=0.96,
                mean_latency_ms=160.0,
            ),
        ]
        for ag in defaults:
            self.register_specialist(ag)

    def register_specialist(self, profile: SpecialistAgentProfile) -> None:
        self.agents[profile.agent_id] = profile
        self.comm_bus.register_agent(profile.agent_id, topics=[profile.role, "all_agents"])

    def allocate_task_contract_net(
        self, conversation_id: str, subtask: AtomicSubTask
    ) -> Tuple[SpecialistAgentProfile, List[ContractNetBid]]:
        """
        Broadcasts a Call-For-Proposal (CFP), evaluates bids from eligible agents,
        and awards the contract to the highest-utility bidder.
        """
        self.comm_bus.send_message(
            conversation_id=conversation_id,
            sender_id="coordinator",
            receiver_id=f"topic:{subtask.required_role}",
            performative=Performative.CFP,
            payload={"task_id": subtask.task_id, "required_tools": subtask.required_tools},
        )

        bids: List[ContractNetBid] = []
        req_tools = set(subtask.required_tools)

        for ag in self.agents.values():
            role_match = 1.0 if ag.role == subtask.required_role else 0.35
            tool_cov = (
                len(req_tools & set(ag.supported_tools)) / float(len(req_tools))
                if req_tools
                else 1.0
            )
            cap_score = round(0.60 * role_match + 0.40 * tool_cov, 4)
            headroom = max(0.05, 1.0 - (ag.active_load / float(max(1, ag.max_concurrency))))
            latency_eff = 200.0 / max(100.0, ag.mean_latency_ms)

            utility = round(
                0.45 * cap_score
                + 0.30 * ag.reliability_score
                + 0.15 * headroom
                + 0.10 * min(1.0, latency_eff),
                4,
            )
            bids.append(
                ContractNetBid(
                    agent_id=ag.agent_id,
                    task_id=subtask.task_id,
                    capability_match=cap_score,
                    reliability_score=ag.reliability_score,
                    load_headroom=round(headroom, 4),
                    utility_score=utility,
                )
            )

        bids.sort(key=lambda b: b.utility_score, reverse=True)
        winner_bid = bids[0]
        winner_agent = self.agents[winner_bid.agent_id]
        winner_agent.active_load += 1

        self.comm_bus.send_message(
            conversation_id=conversation_id,
            sender_id="coordinator",
            receiver_id=winner_agent.agent_id,
            performative=Performative.ACCEPT_PROPOSAL,
            payload={"task_id": subtask.task_id, "utility_score": winner_bid.utility_score},
        )
        return winner_agent, bids

    def release_agent_slot(self, agent_id: str, succeeded: bool = True) -> None:
        ag = self.agents.get(agent_id)
        if ag is None:
            return
        ag.active_load = max(0, ag.active_load - 1)
        if succeeded:
            ag.reliability_score = round(min(0.995, ag.reliability_score + 0.005), 4)
        else:
            ag.reliability_score = round(max(0.50, ag.reliability_score - 0.03), 4)

    def resolve_multi_agent_consensus(
        self,
        proposals: List[Dict[str, str]],
        agent_rankings: Dict[str, List[str]],
    ) -> ConsensusResolution:
        """
        Computes Confidence-Weighted Borda Count across ranked proposal lists
        submitted by participating specialist agents.
        """
        num_props = len(proposals)
        borda_totals: Dict[str, float] = {p["proposal_id"]: 0.0 for p in proposals}
        prop_map = {p["proposal_id"]: p["content"] for p in proposals}

        total_weight = 0.0
        for agent_id, ranked_ids in agent_rankings.items():
            weight = self.agents[agent_id].reliability_score if agent_id in self.agents else 0.85
            total_weight += weight
            for pos, pid in enumerate(ranked_ids):
                if pid in borda_totals:
                    points = float(max(0, num_props - pos))
                    borda_totals[pid] += points * weight

        winner_id = max(borda_totals.items(), key=lambda x: x[1])[0]
        max_possible = max(1e-6, float(num_props) * total_weight)
        agreement = round(min(1.0, borda_totals[winner_id] / max_possible), 4)

        return ConsensusResolution(
            winning_proposal_id=winner_id,
            winning_content=prop_map.get(winner_id, ""),
            borda_scores={k: round(v, 4) for k, v in borda_totals.items()},
            consensus_agreement_ratio=agreement,
        )
