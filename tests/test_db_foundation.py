import uuid
import pytest
from app.repositories.base import TenantRepository
from app.models import User
from app.db.seed import run_seeders

@pytest.mark.asyncio
async def test_idempotent_seeder(db_session):
    await run_seeders(db_session)
    await run_seeders(db_session)  # Second execution must not raise

@pytest.mark.asyncio
async def test_tenant_isolation(db_session):
    tenant_a = uuid.uuid4()
    tenant_b = uuid.uuid4()

    repo_a = TenantRepository(User, db_session, tenant_a)
    repo_b = TenantRepository(User, db_session, tenant_b)

    created = await repo_a.create(email="user@tenanta.com", role="user")
    assert await repo_b.get_by_id(created.id) is None
