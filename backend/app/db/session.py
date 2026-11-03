from __future__ import annotations

import os
import ssl
from typing import AsyncGenerator
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)


def normalize_async_database_url(raw_url: str) -> tuple[str, dict]:
    """
    Converts Neon / Postgres URLs into SQLAlchemy asyncpg-compatible URLs
    and extracts SSL parameters into asyncpg connect_args.
    """
    url = raw_url.strip()
    if url.startswith("postgres://"):
        url = "postgresql+asyncpg://" + url[len("postgres://") :]
    elif url.startswith("postgresql://") and not url.startswith("postgresql+asyncpg://"):
        url = "postgresql+asyncpg://" + url[len("postgresql://") :]

    parsed = urlparse(url)
    query_params = dict(parse_qsl(parsed.query, keep_blank_values=True))

    ssl_mode = query_params.pop("sslmode", None)
    query_params.pop("channel_binding", None)

    connect_args: dict = {}
    is_neon_or_cloud = (
        "neon.tech" in (parsed.hostname or "")
        or "supabase.co" in (parsed.hostname or "")
        or "render.com" in (parsed.hostname or "")
        or ssl_mode in ("require", "verify-ca", "verify-full")
    )

    if is_neon_or_cloud and ssl_mode != "disable":
        ssl_ctx = ssl.create_default_context()
        ssl_ctx.check_hostname = False
        ssl_ctx.verify_mode = ssl.CERT_NONE
        connect_args["ssl"] = ssl_ctx

    clean_query = urlencode(query_params)
    normalized_url = urlunparse(
        (
            parsed.scheme,
            parsed.netloc,
            parsed.path,
            parsed.params,
            clean_query,
            parsed.fragment,
        )
    )
    return normalized_url, connect_args


RAW_DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql+asyncpg://lumo:lumo_dev_password@localhost:5432/lumo_dev",
)

ASYNC_DATABASE_URL, ASYNC_CONNECT_ARGS = normalize_async_database_url(RAW_DATABASE_URL)

engine: AsyncEngine = create_async_engine(
    ASYNC_DATABASE_URL,
    connect_args=ASYNC_CONNECT_ARGS,
    pool_pre_ping=True,
    pool_recycle=300,
    pool_size=int(os.getenv("DB_POOL_SIZE", "5")),
    max_overflow=int(os.getenv("DB_MAX_OVERFLOW", "10")),
    echo=os.getenv("SQL_ECHO", "false").lower() == "true",
)

AsyncSessionLocal = async_sessionmaker(
    bind=engine,
    class_=AsyncSession,
    expire_on_commit=False,
    autoflush=False,
)


async def get_db_session() -> AsyncGenerator[AsyncSession, None]:
    async with AsyncSessionLocal() as session:
        try:
            yield session
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()


# Alias for compatibility with services/api/app/api/v1/*
get_db = get_db_session
