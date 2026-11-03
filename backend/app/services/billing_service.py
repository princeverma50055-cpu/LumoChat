from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import logging
import os
import secrets
from typing import Tuple
from uuid import UUID
import httpx
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.billing_ops import Invoice, Subscription, SubscriptionPlan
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

RAZORPAY_KEY_ID = os.getenv("RAZORPAY_KEY_ID", "rzp_test_lumo_default")
RAZORPAY_KEY_SECRET = os.getenv("RAZORPAY_KEY_SECRET", "lumo_razorpay_secret_key_2026")
RAZORPAY_WEBHOOK_SECRET = os.getenv("RAZORPAY_WEBHOOK_SECRET", "lumo_webhook_secret_2026")

class SignatureVerificationError(ValueError):
    """Raised when Razorpay payment or webhook HMAC-SHA256 signature verification fails."""
    pass

class LumoBillingService:
    def __init__(
        self,
        session: AsyncSession,
        tenant_id: UUID,
        user_id: UUID,
        key_id: str = RAZORPAY_KEY_ID,
        key_secret: str = RAZORPAY_KEY_SECRET,
        webhook_secret: str = RAZORPAY_WEBHOOK_SECRET,
    ):
        self.session = session
        self.tenant_id = tenant_id
        self.user_id = user_id
        self.key_id = key_id
        self.key_secret = key_secret
        self.webhook_secret = webhook_secret

        self.plan_repo = SubscriptionPlanRepository(session)
        self.sub_repo = SubscriptionRepository(session, tenant_id)
        self.invoice_repo = InvoiceRepository(session, tenant_id)

    @staticmethod
    def compute_payment_signature(
        order_id: str, payment_id: str, secret: str = RAZORPAY_KEY_SECRET
    ) -> str:
        """Computes Razorpay standard HMAC-SHA256 over '{order_id}|{payment_id}'."""
        message = f"{order_id}|{payment_id}".encode("utf-8")
        return hmac.new(secret.encode("utf-8"), message, hashlib.sha256).hexdigest()

    @classmethod
    def verify_payment_signature(
        cls,
        order_id: str,
        payment_id: str,
        provided_signature: str,
        secret: str = RAZORPAY_KEY_SECRET,
    ) -> bool:
        expected = cls.compute_payment_signature(order_id, payment_id, secret=secret)
        if not hmac.compare_digest(expected, provided_signature.strip()):
            raise SignatureVerificationError("Invalid Razorpay payment signature.")
        return True

    @staticmethod
    def verify_webhook_signature(
        raw_body: bytes,
        provided_signature: str,
        webhook_secret: str = RAZORPAY_WEBHOOK_SECRET,
    ) -> bool:
        expected = hmac.new(
            webhook_secret.encode("utf-8"), raw_body, hashlib.sha256
        ).hexdigest()
        if not hmac.compare_digest(expected, provided_signature.strip()):
            raise SignatureVerificationError("Invalid Razorpay webhook signature.")
        return True

    async def create_razorpay_checkout_order(self, plan_slug: str) -> CheckoutOrderResponse:
        plan = await self.plan_repo.get_by_slug(plan_slug)
        if plan is None:
            raise ValueError(f"Subscription plan '{plan_slug}' not found.")
        if plan.price_inr_paise <= 0:
            raise ValueError("Free tier does not require a paid Razorpay checkout order.")

        receipt_id = f"lumo_rcpt_{str(self.user_id)[:8]}_{secrets.token_hex(4)}"
        order_id = f"order_{secrets.token_hex(10)}"

        # Attempt live Razorpay Orders API call if live/test credentials are configured
        if not self.key_id.endswith("_default"):
            try:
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
                    if resp.status_code == 200:
                        order_id = resp.json().get("id", order_id)
            except Exception as exc:
                logger.warning(f"Razorpay API unreachable ({exc}); using local deterministic order ID.")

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
        # 1. Verify HMAC-SHA256 payment signature
        self.verify_payment_signature(
            order_id=payload.razorpay_order_id,
            payment_id=payload.razorpay_payment_id,
            provided_signature=payload.razorpay_signature,
            secret=self.key_secret,
        )

        # 2. Load target plan
        plan = await self.plan_repo.get_by_slug(payload.plan_slug)
        if plan is None:
            raise ValueError(f"Subscription plan '{payload.plan_slug}' not found.")

        # 3. Expire any prior active subscription for this user
        existing = await self.sub_repo.get_active_for_user(self.user_id)
        if existing is not None:
            existing.status = "canceled"

        # 4. Create new 30-day active subscription
        period_end = datetime.now(timezone.utc) + timedelta(days=30)
        new_sub: Subscription = await self.sub_repo.create(
            user_id=self.user_id,
            plan_id=plan.id,
            razorpay_subscription_id=payload.razorpay_order_id,
            status="active",
            current_period_end=period_end,
        )

        # 5. Issue paid Invoice record
        invoice: Invoice = await self.invoice_repo.create(
            subscription_id=new_sub.id,
            razorpay_payment_id=payload.razorpay_payment_id,
            amount_inr_paise=plan.price_inr_paise,
            status="paid",
        )

        await self.session.commit()
        await self.session.refresh(new_sub)
        await self.session.refresh(invoice)

        return SubscriptionOut.model_validate(new_sub), InvoiceOut.model_validate(invoice)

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
