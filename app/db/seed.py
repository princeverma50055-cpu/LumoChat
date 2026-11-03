
from __future__ import annotations

import uuid
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import (
    AIModel,
    ModelProvider,
    SubscriptionPlan,
    Tenant,
    User,
    UserPreference,
    UserProfile,
)

DEFAULT_TENANT_ID = uuid.UUID("00000000-0000-0000-0000-000000000001")
SYSTEM_TENANT_ID = uuid.UUID("00000000-0000-0000-0000-000000000003")
ADMIN_USER_ID = uuid.UUID("00000000-0000-0000-0000-000000000002")
LOCAL_PROVIDER_ID = uuid.UUID("00000000-0000-0000-0000-000000000010")


async def seed_lumo_defaults(session: AsyncSession) -> dict:
    """Idempotently seeds LUMO default tenants, admin user, self-hosted AI models, and plans."""
    # 1. Default ProjectX Hub Tenant + System Default Tenant
    for tid, name, slug in (
        (DEFAULT_TENANT_ID, "ProjectX Hub — LUMO Core", "projectxhub"),
        (SYSTEM_TENANT_ID, "Default System Tenant", "system-default"),
    ):
        await session.execute(
            insert(Tenant)
            .values(id=tid, name=name, slug=slug)
            .on_conflict_do_nothing(index_elements=["slug"])
        )

    # 2. Default Admin User
    await session.execute(
        insert(User)
        .values(
            id=ADMIN_USER_ID,
            tenant_id=DEFAULT_TENANT_ID,
            email="prince@projectxhub.in",
            password_hash="$argon2id$v=19$m=65536,t=3,p=4$LumoSaltPlaceholder$LumoHashPlaceholder",
            role="admin",
            is_active=True,
            is_verified=True,
        )
        .on_conflict_do_nothing(index_elements=["tenant_id", "email"])
    )

    # 3. Profile & Preferences
    await session.execute(
        insert(UserProfile)
        .values(
            tenant_id=DEFAULT_TENANT_ID,
            user_id=ADMIN_USER_ID,
            display_name="Prince Verma",
            timezone="Asia/Kolkata",
        )
        .on_conflict_do_nothing(index_elements=["user_id"])
    )
    await session.execute(
        insert(UserPreference)
        .values(
            tenant_id=DEFAULT_TENANT_ID,
            user_id=ADMIN_USER_ID,
            theme="dark",
            default_model_slug="lumo-7b-instruct",
            memory_enabled=True,
        )
        .on_conflict_do_nothing(index_elements=["user_id"])
    )

    # 4. Self-Hosted AI Provider & Models
    await session.execute(
        insert(ModelProvider)
        .values(
            id=LOCAL_PROVIDER_ID,
            name="LUMO Self-Hosted vLLM Engine",
            provider_type="vllm",
            base_url="http://localhost:8001/v1",
            is_enabled=True,
        )
        .on_conflict_do_nothing(index_elements=["name"])
    )

    models = [
        ("lumo-7b-instruct", "LUMO 7B Instruct", 32768, False, True, True),
        ("lumo-coder-14b", "LUMO Coder 14B", 65536, False, True, False),
        ("lumo-vision-7b", "LUMO Vision 7B", 16384, True, True, False),
    ]
    for slug, name, ctx, vision, tools, is_def in models:
        await session.execute(
            insert(AIModel)
            .values(
                provider_id=LOCAL_PROVIDER_ID,
                slug=slug,
                display_name=name,
                context_window=ctx,
                supports_vision=vision,
                supports_tools=tools,
                is_default=is_def,
            )
            .on_conflict_do_nothing(index_elements=["slug"])
        )

    # 5. Subscription Plans (Free, Pro, Enterprise)
    plans = [
        ("free", "LUMO Free", 0, 500_000),
        ("pro", "LUMO Pro", 99900, 10_000_000),
        ("enterprise", "LUMO Enterprise", 499900, 100_000_000),
    ]
    for slug, name, price, quota in plans:
        await session.execute(
            insert(SubscriptionPlan)
            .values(slug=slug, name=name, price_inr_paise=price, monthly_token_quota=quota)
            .on_conflict_do_nothing(index_elements=["slug"])
        )

    await session.commit()
    return {"status": "seeded", "tenant": "projectxhub", "models": len(models), "plans": len(plans)}


async def run_seeders(session: AsyncSession) -> None:
    """Alias for Phase 3/4 compatibility."""
    await seed_lumo_defaults(session)
