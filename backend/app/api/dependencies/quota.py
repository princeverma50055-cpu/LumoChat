from fastapi import Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies.auth import get_current_user
from app.db.session import get_db_session
from app.models.core import User
from app.schemas.billing import TokenQuotaStatusOut
from app.services.billing_service import LumoBillingService

async def enforce_monthly_token_quota(
    current_user: User = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> TokenQuotaStatusOut:
    """Blocks AI generation requests with HTTP 402 when monthly token quota is exhausted."""
    billing_service = LumoBillingService(
        session=session,
        tenant_id=current_user.tenant_id,
        user_id=current_user.id,
    )
    quota_status = await billing_service.get_quota_status()

    if quota_status.quota_exceeded:
        raise HTTPException(
            status_code=status.HTTP_402_PAYMENT_REQUIRED,
            detail=(
                f"Monthly token quota exhausted on plan '{quota_status.plan_name}' "
                f"({quota_status.tokens_used_this_period:,} / {quota_status.monthly_token_quota:,} tokens). "
                "Please upgrade your LUMO subscription."
            ),
        )
    return quota_status
