from __future__ import annotations

import hashlib
import hmac
import time
from dataclasses import dataclass
from typing import Dict, Optional, Set


@dataclass
class SecurityPrincipal:
    tenant_id: str
    user_id: str
    role: str  # "user", "admin", "owner"
    subscription_tier: str = "free"  # "free", "pro", "enterprise"
    mfa_verified: bool = False


@dataclass
class AccessDecision:
    allowed: bool
    reason: str
    signed_capability_token: Optional[str] = None


class PermissionValidator:
    """
    Zero-Trust RBAC + ABAC policy engine governing access to tenant resources,
    high-privilege agent tools, and enterprise AI models.
    """

    ROLE_HIERARCHY: Dict[str, int] = {"user": 1, "admin": 2, "owner": 3}
    TIER_HIERARCHY: Dict[str, int] = {"free": 1, "pro": 2, "enterprise": 3}

    TOOL_MIN_ROLE: Dict[str, str] = {
        "calculator": "user",
        "web_search": "user",
        "library_rag": "user",
        "memory_recall": "user",
        "python_sandbox": "user",
        "tenant_user_moderation": "admin",
        "model_provider_toggle": "admin",
        "tenant_billing_override": "owner",
    }

    MODEL_MIN_TIER: Dict[str, str] = {
        "lumo-local-llama3": "free",
        "lumo-7b-instruct": "free",
        "lumo-vision-7b": "pro",
        "lumo-coder-14b": "pro",
    }

    def __init__(self, signing_secret: str = "lumo-zero-trust-abac-key-2026") -> None:
        self.signing_secret = signing_secret.encode("utf-8")

    def validate_access(
        self,
        principal: SecurityPrincipal,
        resource_tenant_id: str,
        action: str,
        tool_name: Optional[str] = None,
        model_slug: Optional[str] = None,
    ) -> AccessDecision:
        # 1. Strict Tenant Isolation Invariant
        if principal.tenant_id != resource_tenant_id:
            return AccessDecision(
                allowed=False,
                reason=f"Cross-tenant access denied ({principal.tenant_id} != {resource_tenant_id}).",
            )

        # 2. Check Tool RBAC Policy
        if tool_name:
            required_role = self.TOOL_MIN_ROLE.get(tool_name, "admin")
            if self.ROLE_HIERARCHY.get(principal.role, 0) < self.ROLE_HIERARCHY.get(required_role, 99):
                return AccessDecision(
                    allowed=False,
                    reason=f"Tool '{tool_name}' requires minimum role '{required_role}' (current='{principal.role}').",
                )

        # 3. Check Model Subscription Tier ABAC Policy (Admins/Owners bypass tier gates)
        if model_slug and principal.role == "user":
            required_tier = self.MODEL_MIN_TIER.get(model_slug, "free")
            if self.TIER_HIERARCHY.get(principal.subscription_tier, 1) < self.TIER_HIERARCHY.get(required_tier, 1):
                return AccessDecision(
                    allowed=False,
                    reason=f"Model '{model_slug}' requires subscription tier '{required_tier}' (current='{principal.subscription_tier}').",
                )

        cap_token = self._sign_capability(principal, resource_tenant_id, action)
        return AccessDecision(
            allowed=True,
            reason="RBAC and ABAC policies satisfied.",
            signed_capability_token=cap_token,
        )

    def _sign_capability(
        self, principal: SecurityPrincipal, tenant_id: str, action: str
    ) -> str:
        exp = int(time.time()) + 300
        payload = f"{tenant_id}:{principal.user_id}:{principal.role}:{action}:{exp}"
        sig = hmac.new(self.signing_secret, payload.encode("utf-8"), hashlib.sha256).hexdigest()[:24]
        return f"cap_{exp}_{sig}"
