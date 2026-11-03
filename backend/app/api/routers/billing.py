import json
from typing import Dict, List
from fastapi import APIRouter, Depends, Header, HTTPException, Request, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies.auth import get_current_user
from app.db.session import get_db_session
from app.models.core import User
from app.repositories.billing_ops_repo import (
    InvoiceRepository,
    SubscriptionPlanRepository,
    SubscriptionRepository,
)
from app.schemas.billing import (
    CheckoutCreateRequest,
    CheckoutOrderResponse,
    InvoiceOut,
    RazorpayPaymentVerifyRequest,
    SubscriptionOut,
    SubscriptionPlanOut,
    TokenQuotaStatusOut,
)
from app.services.billing_service import (
    LumoBillingService,
    SignatureVerificationError,
)

router = APIRouter(prefix="/api/v1/billing", tags=["LUMO Billing & Subscriptions"])

@router.get("/plans", response_model=List[SubscriptionPlanOut], status_code=status.HTTP_200_OK)
async def list_subscription_plans(
    session: AsyncSession = Depends(get_db_session),
) -> List[SubscriptionPlanOut]:
    repo = SubscriptionPlanRepository(session)
    plans = await repo.list_all_plans()
    return [SubscriptionPlanOut.model_validate(p) for p in plans]

@router.get("/quota", response_model=TokenQuotaStatusOut, status_code=status.HTTP_200_OK)
async def get_current_token_quota(
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> TokenQuotaStatusOut:
    service = LumoBillingService(session, current_user.tenant_id, current_user.id)
    return await service.get_quota_status()

@router.get("/subscription", response_model=SubscriptionOut | None)
async def get_active_subscription(
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> SubscriptionOut | None:
    repo = SubscriptionRepository(session, current_user.tenant_id)
    sub = await repo.get_active_for_user(current_user.id)
    return SubscriptionOut.model_validate(sub) if sub else None

@router.post(
    "/checkout",
    response_model=CheckoutOrderResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_razorpay_checkout(
    payload: CheckoutCreateRequest,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> CheckoutOrderResponse:
    service = LumoBillingService(session, current_user.tenant_id, current_user.id)
    try:
        return await service.create_razorpay_checkout_order(payload.plan_slug)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

@router.post("/verify", status_code=status.HTTP_200_OK)
async def verify_razorpay_payment(
    payload: RazorpayPaymentVerifyRequest,
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> Dict[str, object]:
    service = LumoBillingService(session, current_user.tenant_id, current_user.id)
    try:
        sub_out, inv_out = await service.verify_and_activate_subscription(payload)
        return {
            "status": "verified",
            "subscription": sub_out.model_dump(),
            "invoice": inv_out.model_dump(),
        }
    except SignatureVerificationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

@router.post("/webhook/razorpay", status_code=status.HTTP_200_OK)
async def handle_razorpay_webhook(
    request: Request,
    x_razorpay_signature: str | None = Header(default=None),
) -> Dict[str, str]:
    if not x_razorpay_signature:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Missing X-Razorpay-Signature header",
        )

    raw_body = await request.body()
    try:
        LumoBillingService.verify_webhook_signature(
            raw_body=raw_body,
            provided_signature=x_razorpay_signature,
        )
    except SignatureVerificationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    event_payload = json.loads(raw_body.decode("utf-8"))
    event_type = event_payload.get("event", "unknown")
    return {"status": "acknowledged", "event": event_type}

@router.get("/invoices", response_model=List[InvoiceOut])
async def list_user_invoices(
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> List[InvoiceOut]:
    repo = InvoiceRepository(session, current_user.tenant_id)
    invoices = await repo.list_for_user(current_user.id)
    return [InvoiceOut.model_validate(inv) for inv in invoices]
