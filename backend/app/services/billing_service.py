from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import logging
import os
import secrets
from typing import Any, Dict, Optional, Tuple
from uuid import UUID

import httpx
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.billing_ops import Invoice, Subscription, SubscriptionPlan
from app.models.orders import PaymentEvent, PaymentOrder
from app.repositories.billing_ops_repo import (
    InvoiceRepository,
    SubscriptionPlanRepository,
    SubscriptionRepository,
)
from app.schemas.billing import (
    CheckoutOrderResponse,
    InvoiceOut,
    RazorpayPaymentVerifyRequest,
    SubscriptionOut,
    TokenQuotaStatusOut,
)

logger = logging.getLogger("lumo.billing.service")

INSECURE_PAYMENT_SECRETS = frozenset({
    "",
    "rzp_test_lumo_default",
    "lumo_razorpay_secret_key_2026",
    "lumo_webhook_secret_2026",
})


class SignatureVerificationError(ValueError):
    """Raised when Razorpay payment or webhook HMAC-SHA256 signature verification fails."""


class PaymentProviderNotConfiguredError(RuntimeError):
    """Raised when Razorpay credentials are not configured (never falls back to defaults)."""


class LumoBillingService:
    def __init__(
        self,
        session: AsyncSession,
        tenant_id: UUID,
        user_id: UUID,
        key_id: Optional[str] = None,
        key_secret: Optional[str] = None,
        webhook_secret: Optional[str] = None,
    ) -> None:
        self.session = session
        self.tenant_id = tenant_id
        self.user_id = user_id
        self.key_id = (key_id if key_id is not None else os.getenv("RAZORPAY_KEY_ID", "")).strip()
        self.key_secret = (
            key_secret if key_secret is not None else os.getenv("RAZORPAY_KEY_SECRET", "")
        ).strip()
        self.webhook_secret = (
            webhook_secret
            if webhook_secret is not None
            else os.getenv("RAZORPAY_WEBHOOK_SECRET", "")
        ).strip()

        self.plan_repo = SubscriptionPlanRepository(session)
        self.sub_repo = SubscriptionRepository(session, tenant_id)
        self.invoice_repo = InvoiceRepository(session, tenant_id)

    def _require_razorpay_configured(self) -> None:
        if (
            self.key_id in INSECURE_PAYMENT_SECRETS
            or self.key_secret in INSECURE_PAYMENT_SECRETS
            or len(self.key_secret) < 16
        ):
            raise PaymentProviderNotConfiguredError(
                "PAYMENT_PROVIDER_NOT_CONFIGURED — Set valid RAZORPAY_KEY_ID and RAZORPAY_KEY_SECRET."
            )

    @staticmethod
    def compute_payment_signature(order_id: str, payment_id: str, secret: str) -> str:
        if secret in INSECURE_PAYMENT_SECRETS:
            raise PaymentProviderNotConfiguredError("PAYMENT_PROVIDER_NOT_CONFIGURED")
        message = f"{order_id}|{payment_id}".encode("utf-8")
        return hmac.new(secret.encode("utf-8"), message, hashlib.sha256).hexdigest()

    @classmethod
    def verify_payment_signature(
        cls,
        order_id: str,
        payment_id: str,
        provided_signature: str,
        secret: str,
    ) -> bool:
        expected = cls.compute_payment_signature(order_id, payment_id, secret=secret)
        if not provided_signature or not hmac.compare_digest(expected, provided_signature.strip()):
            raise SignatureVerificationError("Invalid Razorpay payment signature.")
        return True

    @staticmethod
    def verify_webhook_signature(
        raw_body: bytes,
        provided_signature: str,
        webhook_secret: str,
    ) -> bool:
        if webhook_secret in INSECURE_PAYMENT_SECRETS:
            raise PaymentProviderNotConfiguredError("PAYMENT_PROVIDER_NOT_CONFIGURED")
        expected = hmac.new(webhook_secret.encode("utf-8"), raw_body, hashlib.sha256).hexdigest()
        if not provided_signature or not hmac.compare_digest(expected, provided_signature.strip()):
            raise SignatureVerificationError("Invalid Razorpay webhook signature.")
        return True

    async def create_razorpay_checkout_order(self, plan_slug: str) -> CheckoutOrderResponse:
        self._require_razorpay_configured()

        plan = await self.plan_repo.get_by_slug(plan_slug)
        if plan is None:
            raise ValueError(f"Subscription plan '{plan_slug}' not found.")
        if plan.price_inr_paise <= 0:
            raise ValueError("Free tier does not require a paid Razorpay checkout order.")

        receipt_id = f"lumo_rcpt_{str(self.user_id)[:8]}_{secrets.token_hex(4)}"

        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.post(
                "https://api.razorpay.com/v1/orders",
                auth=(self.key_id, self.key_secret),
                json={
                    "amount": plan.price_inr_paise,
                    "currency": "INR",
                    "receipt": receipt_id,
                    "notes": {
                        "tenant_id": str(self.tenant_id),
                        "user_id": str(self.user_id),
                        "plan_slug": plan.slug,
                    },
                },
            )
        if resp.status_code != 200:
            raise PaymentProviderNotConfiguredError(
                f"PAYMENT_PROVIDER_ERROR — Razorpay order creation failed (HTTP {resp.status_code})."
            )

        order_id = str(resp.json().get("id") or "").strip()
        if not order_id:
            raise PaymentProviderNotConfiguredError("Razorpay did not return an order id.")

        # Persist server-owned order row (P0-5)
        order_row = PaymentOrder(
            tenant_id=self.tenant_id,
            user_id=self.user_id,
            plan_id=plan.id,
            razorpay_order_id=order_id,
            amount_inr_paise=plan.price_inr_paise,
            currency="INR",
            status="created",
            receipt=receipt_id,
        )
        self.session.add(order_row)
        await self.session.commit()

        return CheckoutOrderResponse(
            razorpay_order_id=order_id,
            razorpay_key_id=self.key_id,
            plan_slug=plan.slug,
            plan_name=plan.name,
            amount_inr_paise=plan.price_inr_paise,
            currency="INR",
            receipt=receipt_id,
        )

    async def verify_and_activate_subscription(
        self, payload: RazorpayPaymentVerifyRequest
    ) -> Tuple[SubscriptionOut, InvoiceOut]:
        self._require_razorpay_configured()

        # 1. Verify HMAC-SHA256 payment signature
        self.verify_payment_signature(
            order_id=payload.razorpay_order_id,
            payment_id=payload.razorpay_payment_id,
            provided_signature=payload.razorpay_signature,
            secret=self.key_secret,
        )

        # 2. Look up OUR server-created order and verify ownership + replay protection
        order_stmt = select(PaymentOrder).where(
            PaymentOrder.razorpay_order_id == payload.razorpay_order_id,
            PaymentOrder.user_id == self.user_id,
        )
        order_row = (await self.session.execute(order_stmt)).scalar_one_or_none()
        if order_row is None:
            raise SignatureVerificationError("Order not found or does not belong to this user.")
        if order_row.status == "paid" or order_row.razorpay_payment_id is not None:
            raise SignatureVerificationError("Order has already been fulfilled (replay rejected).")

        # 3. Verify payment directly with Razorpay API (amount, order_id, status)
        async with httpx.AsyncClient(timeout=10.0) as client:
            pay_resp = await client.get(
                f"https://api.razorpay.com/v1/payments/{payload.razorpay_payment_id}",
                auth=(self.key_id, self.key_secret),
            )
        if pay_resp.status_code != 200:
            raise SignatureVerificationError("Could not verify payment with Razorpay.")
        pay_data = pay_resp.json()
        if (
            pay_data.get("order_id") != order_row.razorpay_order_id
            or int(pay_data.get("amount", 0)) != order_row.amount_inr_paise
            or pay_data.get("status") not in ("captured", "authorized")
        ):
            raise SignatureVerificationError("Payment amount, order, or capture status mismatch.")

        # 4. Derive plan strictly from OUR order_row.plan_id (never trust client plan_slug)
        plan = await self.plan_repo.get_by_id(order_row.plan_id)
        if plan is None:
            raise ValueError("Associated subscription plan no longer exists.")

        existing = await self.sub_repo.get_active_for_user(self.user_id)
        if existing is not None:
            existing.status = "canceled"

        period_end = datetime.now(timezone.utc) + timedelta(days=30)
        new_sub: Subscription = await self.sub_repo.create(
            user_id=self.user_id,
            plan_id=plan.id,
            razorpay_subscription_id=order_row.razorpay_order_id,
            status="active",
            current_period_end=period_end,
        )
        invoice: Invoice = await self.invoice_repo.create(
            subscription_id=new_sub.id,
            razorpay_payment_id=payload.razorpay_payment_id,
            amount_inr_paise=order_row.amount_inr_paise,
            status="paid",
        )

        order_row.status = "paid"
        order_row.razorpay_payment_id = payload.razorpay_payment_id
        order_row.updated_at = datetime.now(timezone.utc)

        await self.session.commit()
        await self.session.refresh(new_sub)
        await self.session.refresh(invoice)
        return SubscriptionOut.model_validate(new_sub), InvoiceOut.model_validate(invoice)

    async def process_webhook_event(
        self, raw_body: bytes, signature: str, event_payload: Dict[str, Any]
    ) -> Dict[str, str]:
        self.verify_webhook_signature(raw_body, signature, self.webhook_secret)

        event_id = str(event_payload.get("id") or hashlib.sha256(raw_body).hexdigest()[:32])
        event_type = str(event_payload.get("event") or "unknown")

        existing = (
            await self.session.execute(select(PaymentEvent).where(PaymentEvent.event_id == event_id))
        ).scalar_one_or_none()
        if existing is not None:
            return {"status": "duplicate_ignored", "event_id": event_id}

        ev = PaymentEvent(
            event_id=event_id,
            event_type=event_type,
            payload_sha256=hashlib.sha256(raw_body).hexdigest(),
            status="processed",
        )
        self.session.add(ev)
        await self.session.commit()
        return {"status": "processed", "event_id": event_id, "event_type": event_type}

    async def get_quota_status(self) -> TokenQuotaStatusOut:
        now = datetime.now(timezone.utc)
        active_sub = await self.sub_repo.get_active_for_user(self.user_id)

        plan: Optional[SubscriptionPlan] = None
        if active_sub is not None and active_sub.current_period_end > now:
            plan = await self.plan_repo.get_by_id(active_sub.plan_id)
            period_end = active_sub.current_period_end
        else:
            plan = await self.plan_repo.get_by_slug("free")
            period_end = now + timedelta(days=30)

        quota = int(plan.monthly_token_quota) if plan else 500_000
        plan_slug = plan.slug if plan else "free"
        plan_name = plan.name if plan else "LUMO Free"

        period_start = period_end - timedelta(days=30)
        used = await self.sub_repo.sum_user_tokens_since(self.user_id, period_start)
        remaining = max(0, quota - used)
        util_pct = round(min(100.0, (used / max(1, quota)) * 100.0), 2)

        return TokenQuotaStatusOut(
            user_id=self.user_id,
            tenant_id=self.tenant_id,
            plan_slug=plan_slug,
            plan_name=plan_name,
            monthly_token_quota=quota,
            tokens_used_this_period=used,
            tokens_remaining=remaining,
            utilization_pct=util_pct,
            current_period_end=period_end,
            quota_exceeded=(used >= quota),
        )
