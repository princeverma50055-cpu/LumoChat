from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Tuple


@dataclass
class PairwiseMatchResult:
    prompt_id: str
    model_a: str
    model_b: str
    winner: str  # "model_a", "model_b", "tie"
    position_swapped_consistent: bool = True


@dataclass
class ArenaLeaderboardEntry:
    model_slug: str
    elo_rating: float
    btl_skill_strength: float
    wins: int
    losses: int
    ties: int
    win_rate: float
    mean_latency_ms: float
    cost_per_1k_inr: float
    is_pareto_optimal: bool = False


class ModelArenaComparator:
    """
    Computes Elo ratings, iterative MM Bradley-Terry-Luce (BTL) skill strengths,
    and Cost-Latency-Quality Pareto frontiers across competing LUMO models.
    """

    def __init__(self, base_elo: float = 1200.0, k_factor: float = 32.0) -> None:
        self.base_elo = base_elo
        self.k_factor = k_factor

    def compute_leaderboard(
        self,
        matches: List[PairwiseMatchResult],
        model_latency_ms: Dict[str, float],
        model_cost_inr: Dict[str, float],
    ) -> List[ArenaLeaderboardEntry]:
        models = sorted(
            {m.model_a for m in matches}
            | {m.model_b for m in matches}
            | set(model_latency_ms.keys())
        )
        elos: Dict[str, float] = {m: self.base_elo for m in models}
        wins: Dict[str, int] = {m: 0 for m in models}
        losses: Dict[str, int] = {m: 0 for m in models}
        ties: Dict[str, int] = {m: 0 for m in models}

        # 1. Incremental Elo Update
        for match in matches:
            ra = elos[match.model_a]
            rb = elos[match.model_b]
            ea = 1.0 / (1.0 + math.pow(10.0, (rb - ra) / 400.0))
            eb = 1.0 - ea

            if match.winner == "model_a":
                sa, sb = 1.0, 0.0
                wins[match.model_a] += 1
                losses[match.model_b] += 1
            elif match.winner == "model_b":
                sa, sb = 0.0, 1.0
                wins[match.model_b] += 1
                losses[match.model_a] += 1
            else:
                sa, sb = 0.5, 0.5
                ties[match.model_a] += 1
                ties[match.model_b] += 1

            elos[match.model_a] = ra + self.k_factor * (sa - ea)
            elos[match.model_b] = rb + self.k_factor * (sb - eb)

        # 2. Bradley-Terry-Luce (BTL) Iterative Minorization-Maximization
        btl_strengths = self._fit_bradley_terry_luce(models, matches)

        entries: List[ArenaLeaderboardEntry] = []
        for m in models:
            total_games = wins[m] + losses[m] + ties[m]
            wr = (wins[m] + 0.5 * ties[m]) / float(max(1, total_games))
            entries.append(
                ArenaLeaderboardEntry(
                    model_slug=m,
                    elo_rating=round(elos[m], 2),
                    btl_skill_strength=btl_strengths.get(m, 1.0),
                    wins=wins[m],
                    losses=losses[m],
                    ties=ties[m],
                    win_rate=round(wr, 4),
                    mean_latency_ms=model_latency_ms.get(m, 200.0),
                    cost_per_1k_inr=model_cost_inr.get(m, 0.05),
                )
            )

        # 3. Mark Pareto-Optimal Models (higher Elo AND lower/equal latency or cost)
        for cand in entries:
            dominated = any(
                (other.model_slug != cand.model_slug)
                and (other.elo_rating >= cand.elo_rating)
                and (other.mean_latency_ms <= cand.mean_latency_ms)
                and (
                    other.elo_rating > cand.elo_rating
                    or other.mean_latency_ms < cand.mean_latency_ms
                )
                for other in entries
            )
            cand.is_pareto_optimal = not dominated

        entries.sort(key=lambda e: e.elo_rating, reverse=True)
        return entries

    @staticmethod
    def _fit_bradley_terry_luce(
        models: List[str], matches: List[PairwiseMatchResult], iterations: int = 20
    ) -> Dict[str, float]:
        if not models:
            return {}
        strengths: Dict[str, float] = {m: 1.0 for m in models}
        effective_wins: Dict[str, float] = {m: 0.5 for m in models}  # Laplace smoothing prior
        pair_counts: Dict[Tuple[str, str], float] = {}

        for match in matches:
            a, b = match.model_a, match.model_b
            pair_counts[(a, b)] = pair_counts.get((a, b), 0.0) + 1.0
            pair_counts[(b, a)] = pair_counts.get((b, a), 0.0) + 1.0
            if match.winner == "model_a":
                effective_wins[a] += 1.0
            elif match.winner == "model_b":
                effective_wins[b] += 1.0
            else:
                effective_wins[a] += 0.5
                effective_wins[b] += 0.5

        for _ in range(iterations):
            new_s: Dict[str, float] = {}
            for i in models:
                denom = sum(
                    pair_counts.get((i, j), 0.0) / max(1e-9, strengths[i] + strengths[j])
                    for j in models
                    if j != i
                )
                new_s[i] = effective_wins[i] / denom if denom > 0 else strengths[i]
            mean_val = sum(new_s.values()) / float(len(new_s)) or 1.0
            strengths = {k: v / mean_val for k, v in new_s.items()}

        return {k: round(v, 4) for k, v in strengths.items()}
