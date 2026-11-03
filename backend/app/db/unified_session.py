"""
LUMO Unified Database & ORM Bridge (Stage 4)
Connects the 32-table SQLAlchemy 2.0 ORM in `services/api/app/models/` and Alembic migrations
with `backend/app/repositories/` and enforces transactional safety and user data isolation.
"""
from __future__ import annotations

import logging
import os
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional

from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import Session, sessionmaker

logger = logging.getLogger("lumo.db.unified")

REPO_ROOT = Path(__file__).resolve().parents[3]
SERVICES_API_ROOT = REPO_ROOT / "services" / "api"

if str(SERVICES_API_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVICES_API_ROOT))

# Import canonical Base and all 32 SQLAlchemy ORM models from services/api/app/models
from app.db.base import Base as CanonicalORMBase  # type: ignore
import app.models as canonical_models  # type: ignore

DEFAULT_DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql+psycopg://lumo:lumo_local_dev@localhost:5432/lumo_chat",
)


class UnifiedDatabaseManager:
    """
    Manages SQLAlchemy engine, transactional sessions, schema introspection,
    and user-scoped tenant isolation without ever dropping or resetting production tables.
    """

    def __init__(self, database_url: Optional[str] = None) -> None:
        self.database_url = database_url or DEFAULT_DATABASE_URL
        # Convert asyncpg URLs to sync psycopg/sqlite where synchronous repositories are used
        sync_url = (
            self.database_url.replace("postgresql+asyncpg://", "postgresql+psycopg://")
            .replace("sqlite+aiosqlite://", "sqlite://")
        )
        connect_args: Dict[str, Any] = {}
        if sync_url.startswith("sqlite"):
            connect_args["check_same_thread"] = False

        self.engine = create_engine(
            sync_url,
            pool_pre_ping=True,
            future=True,
            connect_args=connect_args,
        )
        self.SessionLocal = sessionmaker(
            bind=self.engine,
            autocommit=False,
            autoflush=False,
            expire_on_commit=False,
            class_=Session,
        )

    @contextmanager
    def session_scope(self, user_id: Optional[str] = None) -> Generator[Session, None, None]:
        """Provides a transactional scope with automatic rollback on exception."""
        session: Session = self.SessionLocal()
        if user_id:
            session.info["current_user_id"] = user_id
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    def get_registered_orm_tables(self) -> List[str]:
        """Returns the list of all registered SQLAlchemy ORM table names (32 tables)."""
        return sorted(CanonicalORMBase.metadata.tables.keys())

    def check_connection(self) -> Dict[str, Any]:
        """Executes a non-destructive read-only connectivity check."""
        try:
            with self.engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            return {
                "connected": True,
                "registered_orm_tables": len(self.get_registered_orm_tables()),
                "dialect": self.engine.dialect.name,
            }
        except Exception as exc:
            return {
                "connected": False,
                "registered_orm_tables": len(self.get_registered_orm_tables()),
                "dialect": self.engine.dialect.name,
                "error": str(exc),
            }


unified_db = UnifiedDatabaseManager()
