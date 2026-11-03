from __future__ import annotations

from pathlib import Path
import re
import uuid

from app.models.core import Tenant, User
from app.repositories.base import TenantRepository


def test_master_sql_contains_32_tables_and_pgvector() -> None:
    sql_path = Path(__file__).resolve().parents[1] / "sql" / "master_schema.sql"
    sql_text = sql_path.read_text(encoding="utf-8")
    tables = re.findall(r"CREATE TABLE IF NOT EXISTS (\w+)", sql_text)
    assert len(set(tables)) == 32
    assert 'CREATE EXTENSION IF NOT EXISTS "vector"' in sql_text


def test_tenant_repository_initialization() -> None:
    tid = uuid.uuid4()
    repo = TenantRepository(User, session=None, tenant_id=tid)  # type: ignore[arg-type]
    assert repo.tenant_id == tid
    assert repo.model is User
