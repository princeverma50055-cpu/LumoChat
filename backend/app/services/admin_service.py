from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from uuid import UUID
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.ai.registry import AIModelConfig, ModelRegistry, model_registry
from app.ai.telemetry import HardwareTelemetry, hardware_telemetry
from app.models.ai_agents import AIModel, ModelProvider
from app.models.billing_ops import APIKey, Invoice, Subscription
from app.models.chat import Conversation, Message
from app.models.core import Tenant, User
from app.models.rag import Document
from app.repositories.admin_repo import (
    AdminAIRuntimeRepository,
    AdminAuditLogRepository,
    AdminUserRepository,
)
from app.schemas.admin import (
    AdminAIModelOut,
    AdminAIModelUpdateRequest,
    AdminAuditLogOut,
    AdminModelProviderOut,
    AdminModelProviderToggleRequest,
    AdminOperationsSummaryOut,
    AdminUserModerationRequest,
    AdminUserOut,
)

class LumoAdminService:
    def __init__(
        self,
        session: AsyncSession,
        tenant_id: UUID,
        actor_user_id: UUID,
        registry: ModelRegistry = model_registry,
        telemetry: HardwareTelemetry = hardware_telemetry,
    ):
        self.session = session
        self.tenant_id = tenant_id
        self.actor_user_id = actor_user_id
        self.registry = registry
        self.telemetry = telemetry

        self.user_repo = AdminUserRepository(session, tenant_id)
        self.audit_repo = AdminAuditLogRepository(session, tenant_id)
        self.ai_repo = AdminAIRuntimeRepository(session)

    async def record_audit_event(
        self,
        action: str,
        resource_type: str,
        resource_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        ip_address: Optional[str] = None,
    ) -> AdminAuditLogOut:
        log_entry = await self.audit_repo.create(
            user_id=self.actor_user_id,
            action=action,
            resource_type=resource_type,
            resource_id=resource_id,
            metadata_json=metadata or {},
            ip_address=ip_address,
        )
        await self.session.commit()
        await self.session.refresh(log_entry)
        return AdminAuditLogOut.model_validate(log_entry)

    async def moderate_user(
        self,
        target_user_id: UUID,
        payload: AdminUserModerationRequest,
        ip_address: Optional[str] = None,
    ) -> AdminUserOut:
        user = await self.user_repo.get_by_id(target_user_id)
        if user is None:
            raise ValueError("Target user not found in tenant scope.")

        if user.id == self.actor_user_id and payload.is_active is False:
            raise PermissionError("Administrators cannot deactivate their own account.")

        changes: Dict[str, Any] = {}
        if payload.is_active is not None:
            user.is_active = payload.is_active
            changes["is_active"] = payload.is_active

        if payload.role is not None:
            user.role = payload.role
            changes["role"] = payload.role

        revoked_sessions = 0
        if payload.revoke_all_sessions or payload.is_active is False:
            revoked_sessions = await self.user_repo.revoke_all_user_sessions(user.id)
            changes["revoked_sessions"] = revoked_sessions

        user.updated_at = datetime.now(timezone.utc)
        await self.session.commit()
        await self.session.refresh(user)

        await self.record_audit_event(
            action="admin.user.moderate",
            resource_type="user",
            resource_id=str(user.id),
            metadata=changes,
            ip_address=ip_address,
        )
        return AdminUserOut.model_validate(user)

    async def toggle_model_provider(
        self,
        provider_id: UUID,
        payload: AdminModelProviderToggleRequest,
        ip_address: Optional[str] = None,
    ) -> AdminModelProviderOut:
        provider = await self.ai_repo.get_provider_by_id(provider_id)
        if provider is None:
            raise ValueError("Model provider not found.")

        provider.is_enabled = payload.is_enabled
        if payload.base_url:
            provider.base_url = payload.base_url.rstrip("/")

        await self.session.commit()
        await self.session.refresh(provider)

        await self.record_audit_event(
            action="admin.ai_provider.toggle",
            resource_type="model_provider",
            resource_id=str(provider.id),
            metadata={"name": provider.name, "is_enabled": provider.is_enabled, "base_url": provider.base_url},
            ip_address=ip_address,
        )
        return AdminModelProviderOut.model_validate(provider)

    async def update_ai_model_runtime(
        self,
        model_slug: str,
        payload: AdminAIModelUpdateRequest,
        ip_address: Optional[str] = None,
    ) -> AdminAIModelOut:
        db_model = await self.ai_repo.get_model_by_slug(model_slug)
        if db_model is None:
            raise ValueError(f"AI Model '{model_slug}' not found in database.")

        if payload.is_default is True:
            await self.ai_repo.clear_default_models()
            db_model.is_default = True
        elif payload.is_default is False:
            db_model.is_default = False

        if payload.context_window is not None:
            db_model.context_window = payload.context_window
        if payload.supports_vision is not None:
            db_model.supports_vision = payload.supports_vision
        if payload.supports_tools is not None:
            db_model.supports_tools = payload.supports_tools

        await self.session.commit()
        await self.session.refresh(db_model)

        # Synchronize live in-memory ModelRegistry
        if model_slug in self.registry._models:
            live_cfg: AIModelConfig = self.registry._models[model_slug]
            if payload.context_window is not None:
                live_cfg.context_window = payload.context_window
            if payload.supports_vision is not None:
                live_cfg.supports_vision = payload.supports_vision
            if payload.supports_tools is not None:
                live_cfg.supports_tools = payload.supports_tools
            if payload.is_default is True:
                for m in self.registry._models.values():
                    m.is_default = (m.slug == model_slug)

        await self.record_audit_event(
            action="admin.ai_model.update",
            resource_type="ai_model",
            resource_id=model_slug,
            metadata=payload.model_dump(exclude_unset=True),
            ip_address=ip_address,
        )
        return AdminAIModelOut.model_validate(db_model)

    async def get_operations_summary(self) -> AdminOperationsSummaryOut:
        tenants_cnt = int((await self.session.execute(select(func.count(Tenant.id)))).scalar_one() or 1)
        users_cnt = int(
            (await self.session.execute(select(func.count(User.id)).where(User.tenant_id == self.tenant_id))).scalar_one() or 0
        )
        active_users_cnt = int(
            (
                await self.session.execute(
                    select(func.count(User.id)).where(User.tenant_id == self.tenant_id, User.is_active.is_(True))
                )
            ).scalar_one()
            or 0
        )
        convs_cnt = int(
            (await self.session.execute(select(func.count(Conversation.id)).where(Conversation.tenant_id == self.tenant_id))).scalar_one() or 0
        )
        msgs_cnt = int(
            (await self.session.execute(select(func.count(Message.id)).where(Message.tenant_id == self.tenant_id))).scalar_one() or 0
        )
        tokens_sum = int(
            (
                await self.session.execute(
                    select(func.coalesce(func.sum(Message.token_count), 0)).where(Message.tenant_id == self.tenant_id)
                )
            ).scalar_one()
            or 0
        )
        docs_cnt = int(
            (await self.session.execute(select(func.count(Document.id)).where(Document.tenant_id == self.tenant_id))).scalar_one() or 0
        )
        keys_cnt = int(
            (
                await self.session.execute(
                    select(func.count(APIKey.id)).where(APIKey.tenant_id == self.tenant_id, APIKey.revoked_at.is_(None))
                )
            ).scalar_one()
            or 0
        )
        subs_cnt = int(
            (
                await self.session.execute(
                    select(func.count(Subscription.id)).where(
                        Subscription.tenant_id == self.tenant_id, Subscription.status == "active"
                    )
                )
            ).scalar_one()
            or 0
        )
        revenue_paise = int(
            (
                await self.session.execute(
                    select(func.coalesce(func.sum(Invoice.amount_inr_paise), 0)).where(
                        Invoice.tenant_id == self.tenant_id, Invoice.status == "paid"
                    )
                )
            ).scalar_one()
            or 0
        )
        providers_cnt = int(
            (await self.session.execute(select(func.count(ModelProvider.id)).where(ModelProvider.is_enabled.is_(True)))).scalar_one() or 1
        )
        models_cnt = len(self.registry.list_models())

        return AdminOperationsSummaryOut(
            total_tenants=tenants_cnt,
            total_users=users_cnt,
            active_users=active_users_cnt,
            total_conversations=convs_cnt,
            total_messages=msgs_cnt,
            total_tokens_processed=tokens_sum,
            total_documents_indexed=docs_cnt,
            total_active_api_keys=keys_cnt,
            active_paid_subscriptions=subs_cnt,
            total_revenue_inr_paise=revenue_paise,
            enabled_model_providers=providers_cnt,
            registered_ai_models=models_cnt,
            gpu_telemetry=self.telemetry.get_gpu_telemetry(),
            database_status="healthy",
        )
