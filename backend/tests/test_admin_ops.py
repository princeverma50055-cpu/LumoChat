from datetime import datetime, timezone
import uuid
import pytest
from pydantic import ValidationError

from app.ai.registry import ModelRegistry
from app.models.ai_agents import AIModel
from app.models.core import User
from app.schemas.admin import (
    AdminAIModelUpdateRequest,
    AdminUserModerationRequest,
)
from app.services.admin_service import LumoAdminService

def test_admin_moderation_schema_role_validation():
    req = AdminUserModerationRequest(is_active=True, role="admin", revoke_all_sessions=True)
    assert req.role == "admin"

    with pytest.raises(ValidationError):
        AdminUserModerationRequest(role="super_hacker")  # type: ignore[arg-type]

@pytest.mark.asyncio
async def test_admin_cannot_deactivate_own_account():
    tenant_id = uuid.uuid4()
    admin_id = uuid.uuid4()

    admin_user = User(
        id=admin_id,
        tenant_id=tenant_id,
        email="prince@projectxhub.in",
        password_hash="hashed",
        role="admin",
        is_active=True,
        is_verified=True,
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
    )

    class StubSession:
        async def commit(self):
            pass

        async def refresh(self, obj):
            pass

    service = LumoAdminService(
        session=StubSession(),  # type: ignore[arg-type]
        tenant_id=tenant_id,
        actor_user_id=admin_id,
    )

    async def mock_get_by_id(_uid):
        return admin_user

    service.user_repo.get_by_id = mock_get_by_id  # type: ignore[assignment]

    with pytest.raises(PermissionError, match="cannot deactivate their own account"):
        await service.moderate_user(
            target_user_id=admin_id,
            payload=AdminUserModerationRequest(is_active=False),
        )

@pytest.mark.asyncio
async def test_ai_model_runtime_syncs_in_memory_registry():
    tenant_id = uuid.uuid4()
    actor_id = uuid.uuid4()
    reg = ModelRegistry()

    db_model = AIModel(
        id=uuid.uuid4(),
        provider_id=uuid.uuid4(),
        slug="lumo-coder-14b",
        display_name="LUMO Coder 14B",
        context_window=65536,
        supports_vision=False,
        supports_tools=True,
        is_default=False,
        created_at=datetime.now(timezone.utc),
    )

    class StubSession:
        async def commit(self):
            pass

        async def refresh(self, obj):
            pass

    service = LumoAdminService(
        session=StubSession(),  # type: ignore[arg-type]
        tenant_id=tenant_id,
        actor_user_id=actor_id,
        registry=reg,
    )

    async def mock_get_by_slug(_slug):
        return db_model

    async def mock_clear_defaults():
        pass

    async def mock_record_audit(*args, **kwargs):
        return None

    service.ai_repo.get_model_by_slug = mock_get_by_slug  # type: ignore[assignment]
    service.ai_repo.clear_default_models = mock_clear_defaults  # type: ignore[assignment]
    service.record_audit_event = mock_record_audit  # type: ignore[assignment]

    updated = await service.update_ai_model_runtime(
        model_slug="lumo-coder-14b",
        payload=AdminAIModelUpdateRequest(context_window=131072, is_default=True),
    )

    assert updated.context_window == 131072
    assert updated.is_default is True
    assert reg.get_model("lumo-coder-14b").context_window == 131072
    assert reg.get_default_model().slug == "lumo-coder-14b"
