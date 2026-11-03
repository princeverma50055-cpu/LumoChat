from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class RequestCostRecord:
    request_id: str
    tenant_id: str
    model_slug: str
    prompt_tokens: int
    cached_tokens: int
    completion_tokens: int
    gpu_time_ms: float
    total_cost_inr_paise: float
    cache_savings_inr_paise: float


@dataclass
class TenantFinOpsReport:
    tenant_id: str
    total_requests: int
    total_cost_inr_rupees: float
    total_cache_savings_inr_rupees: float
    subscription_revenue_inr_rupees: float
    gross_margin_percentage: float
    cost_by_model_inr_rupees: Dict[str, float] = field(default_factory=dict)


class FinOpsCostAnalyzer:
    """
    Calculates real-time INR Paise unit economics across GPU compute time,
    model token tiers, prefix cache savings, and tenant subscription gross margins.
    """

    # Cost in INR paise per 1,000 tokens (100 paise = ₹1.00)
    MODEL_RATE_PAISE_PER_1K: Dict[str, float] = {
        "lumo-local-llama3": 2.0,    # ₹0.02 / 1K tokens
        "lumo-7b-instruct": 5.0,     # ₹0.05 / 1K tokens
        "lumo-vision-7b": 10.0,      # ₹0.10 / 1K tokens
        "lumo-coder-14b": 12.0,      # ₹0.12 / 1K tokens
    }
    GPU_SECOND_COST_PAISE = 8.5  # Self-hosted GPU amortized power + hardware paise/sec

    def __init__(self) -> None:
        self._records: Dict[str, List[RequestCostRecord]] = defaultdict(list)

    def attribute_request_cost(
        self,
        request_id: str,
        tenant_id: str,
        model_slug: str,
        prompt_tokens: int,
        cached_tokens: int,
        completion_tokens: int,
        gpu_time_ms: float,
    ) -> RequestCostRecord:
        rate = self.MODEL_RATE_PAISE_PER_1K.get(model_slug, 5.0)
        uncached_prompt = max(0, prompt_tokens - cached_tokens)

        token_cost_paise = (
            ((uncached_prompt + (cached_tokens * 0.20) + (completion_tokens * 1.5)) / 1000.0)
            * rate
        )
        gpu_cost_paise = (gpu_time_ms / 1000.0) * self.GPU_SECOND_COST_PAISE
        total_paise = round(token_cost_paise + gpu_cost_paise, 4)

        savings_paise = round(((cached_tokens * 0.80) / 1000.0) * rate, 4)

        rec = RequestCostRecord(
            request_id=request_id,
            tenant_id=tenant_id,
            model_slug=model_slug,
            prompt_tokens=prompt_tokens,
            cached_tokens=cached_tokens,
            completion_tokens=completion_tokens,
            gpu_time_ms=gpu_time_ms,
            total_cost_inr_paise=total_paise,
            cache_savings_inr_paise=savings_paise,
        )
        self._records[tenant_id].append(rec)
        return rec

    def generate_tenant_finops_report(
        self,
        tenant_id: str,
        monthly_subscription_inr_paise: int = 99900,  # Default ₹999.00 Pro plan
    ) -> TenantFinOpsReport:
        recs = self._records.get(tenant_id, [])
        total_cost_paise = sum(r.total_cost_inr_paise for r in recs)
        total_savings_paise = sum(r.cache_savings_inr_paise for r in recs)

        by_model_paise: Dict[str, float] = defaultdict(float)
        for r in recs:
            by_model_paise[r.model_slug] += r.total_cost_inr_paise

        rev_rupees = round(monthly_subscription_inr_paise / 100.0, 2)
        cost_rupees = round(total_cost_paise / 100.0, 4)
        savings_rupees = round(total_savings_paise / 100.0, 4)

        if monthly_subscription_inr_paise > 0:
            margin_pct = round(
                ((monthly_subscription_inr_paise - total_cost_paise) / float(monthly_subscription_inr_paise))
                * 100.0,
                2,
            )
        else:
            margin_pct = 0.0

        return TenantFinOpsReport(
            tenant_id=tenant_id,
            total_requests=len(recs),
            total_cost_inr_rupees=cost_rupees,
            total_cache_savings_inr_rupees=savings_rupees,
            subscription_revenue_inr_rupees=rev_rupees,
            gross_margin_percentage=margin_pct,
            cost_by_model_inr_rupees={
                k: round(v / 100.0, 4) for k, v in by_model_paise.items()
            },
        )
