from datetime import datetime
from typing import Literal, Optional
from uuid import UUID
from pydantic import BaseModel, ConfigDict, Field

PlanSlugType = Literal["free", "pro", "enterprise"]
SubscriptionStatusType = Literal["active", "past_due", "canceled", "expired"]
InvoiceStatusType = Literal["pending", "paid", "failed", "refunded"]

# --- Subscription Plans ---
class SubscriptionPlanOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: UUID
    slug: str
    name: str
    price_inr_paise: int = Field(..., description="Price in INR paise (e.g. 99900 = ₹999.00)")
    monthly_token_quota: int
    created_at: datetime

    @property
    def price_inr_rupees(self) -> float:
        return round(self.price_inr_paise / 100.0, 2)

# --- Razorpay Checkout & Verification ---
class CheckoutCreateRequest(BaseModel):
    plan_slug: PlanSlugType = Field(..., examples=["pro"])

class CheckoutOrderResponse(BaseModel):
    razorpay_order_id: str
    razorpay_key_id: str
    plan_slug: str
    plan_name: str
    amount_inr_paise: int
    currency: str = "INR"
    receipt: str

class RazorpayPaymentVerifyRequest(BaseModel):
    plan_slug: PlanSlugType
    razorpay_order_id: str = Field(..., min_length=6, max_length=120)
    razorpay_payment_id: str = Field(..., min_length=6, max_length=120)
    razorpay_signature: str = Field(..., min_length=32, max_length=256)

# --- Subscriptions & Invoices ---
class SubscriptionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: UUID
    tenant_id: UUID
    user_id: UUID
    plan_id: UUID
    razorpay_subscription_id: Optional[str] = None
    status: SubscriptionStatusType
    current_period_end: datetime
    created_at: datetime

class InvoiceOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: UUID
    tenant_id: UUID
    subscription_id: UUID
    razorpay_payment_id: Optional[str] = None
    amount_inr_paise: int
    status: InvoiceStatusType
    issued_at: datetime

class TokenQuotaStatusOut(BaseModel):
    user_id: UUID
    tenant_id: UUID
    plan_slug: str
    plan_name: str
    monthly_token_quota: int
    tokens_used_this_period: int
    tokens_remaining: int
    utilization_pct: float
    current_period_end: datetime
    quota_exceeded: bool
