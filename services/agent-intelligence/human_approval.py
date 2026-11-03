from __future__ import annotations

import hashlib
import hmac
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class ApprovalRequestTicket:
    ticket_id: str = field(default_factory=lambda: f"hitl_{uuid.uuid4().hex[:12]}")
    workflow_id: str = ""
    task_id: str = ""
    action_summary: str = ""
    risk_level: str = "high"  # "low", "medium", "high", "critical"
    status: str = "pending"   # "auto_approved", "pending", "approved", "rejected", "expired"
    approver_id: Optional[str] = None
    hmac_approval_token: Optional[str] = None
    created_at_ts: float = field(default_factory=time.time)
    expires_at_ts: float = field(default_factory=lambda: time.time() + 900.0)


class HumanApprovalGate:
    """
    Governs Human-in-the-Loop (HITL) authorization for high/critical risk
    agent operations using HMAC-SHA256 signed tickets.
    """

    def __init__(
        self,
        Require_hitl_for_levels: Tuple[str, ...] = ("high", "critical"),
        signing_secret: str = "lumo-hitl-approval-secret-2026",
    ) -> None:
        self.require_levels = set(Require_hitl_for_levels)
        self.signing_secret = signing_secret.encode("utf-8")
        self.tickets: Dict[str, ApprovalRequestTicket] = {}

    def evaluate_or_request_approval(
        self,
        workflow_id: str,
        task_id: str,
        action_summary: str,
        risk_level: str,
        auto_approve_high_in_autonomous_mode: bool = False,
    ) -> ApprovalRequestTicket:
        ticket = ApprovalRequestTicket(
            workflow_id=workflow_id,
            task_id=task_id,
            action_summary=action_summary,
            risk_level=risk_level,
        )

        if risk_level not in self.require_levels or (
            auto_approve_high_in_autonomous_mode and risk_level != "critical"
        ):
            ticket.status = "auto_approved"
            ticket.approver_id = "system_policy_auto"
            ticket.hmac_approval_token = self._sign_ticket(ticket, "system_policy_auto")
        else:
            ticket.status = "pending"

        self.tickets[ticket.ticket_id] = ticket
        return ticket

    def submit_human_decision(
        self,
        ticket_id: str,
        approver_id: str,
        approved: bool,
        current_ts: Optional[float] = None,
    ) -> ApprovalRequestTicket:
        now = current_ts if current_ts is not None else time.time()
        ticket = self.tickets.get(ticket_id)
        if ticket is None:
            raise KeyError(f"HITL ticket '{ticket_id}' not found.")

        if now > ticket.expires_at_ts:
            ticket.status = "expired"
            return ticket

        ticket.approver_id = approver_id
        if approved:
            ticket.status = "approved"
            ticket.hmac_approval_token = self._sign_ticket(ticket, approver_id)
        else:
            ticket.status = "rejected"
            ticket.hmac_approval_token = None

        return ticket

    def verify_approval_token(self, ticket_id: str, token: str) -> bool:
        ticket = self.tickets.get(ticket_id)
        if ticket is None or ticket.status not in ("approved", "auto_approved"):
            return False
        if not ticket.approver_id or not ticket.hmac_approval_token:
            return False
        expected = self._sign_ticket(ticket, ticket.approver_id)
        return hmac.compare_digest(expected, token)

    def _sign_ticket(self, ticket: ApprovalRequestTicket, approver_id: str) -> str:
        payload = (
            f"{ticket.ticket_id}:{ticket.workflow_id}:{ticket.task_id}:"
            f"{ticket.risk_level}:{approver_id}"
        ).encode("utf-8")
        return hmac.new(self.signing_secret, payload, hashlib.sha256).hexdigest()
