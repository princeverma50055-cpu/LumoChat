"""
LUMO Platform — Isolated Async Pytest Fixtures
Parent Organization: ProjectX Hub (https://projectxhub.in)
Founder & Owner: Prince Verma
"""

from __future__ import annotations

import os
from typing import AsyncGenerator

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

os.environ["LUMO_ENV"] = "test"
os.environ["SMTP_ENABLED"] = "false"

from app.db.base import Base
from app.db.session import get_db_session
from app.main import app
from app.middleware.rate_limit import auth_rate_limiter


@pytest_asyncio.fixture()
async def test_db_engine() -> AsyncGenerator[AsyncEngine, None]:
    engine = create_async_engine(
        "sqlite+aiosqlite:///:memory:",
        echo=False,
        future=True,
    )
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield engine
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
    await engine.dispose()


@pytest_asyncio.fixture()
async def client(test_db_engine: AsyncEngine) -> AsyncGenerator[AsyncClient, None]:
    auth_rate_limiter.reset()
    session_maker = async_sessionmaker(
        bind=test_db_engine,
        class_=AsyncSession,
        expire_on_commit=False,
        autoflush=False,
    )

    async def _override_get_db() -> AsyncGenerator[AsyncSession, None]:
        async with session_maker() as session:
            yield session

    app.dependency_overrides[get_db_session] = _override_get_db
    transport = ASGITransport(app=app)
    async with AsyncClient(
        transport=transport, base_url="http://testserver"
    ) as ac:
        yield ac
    app.dependency_overrides.clear()
