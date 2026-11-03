"""
LUMO Platform — Developer API Keys (lumo_live_ / lumo_test_), API Usage & Usage Logs
Parent Organization: ProjectX Hub (https://projectxhub.in)
Founder & Owner: Prince Verma
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Optional

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Uuid,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, TimestampMixin, UUIDPrimaryKeyMixin


class ApiKey(Base, UUIDPrimaryKeyMixin, TimestampMixin):
    __tablename__ = "api_keys"
    __table_args__ = (
        Index("ix_api_keys_user_active", "user_id", "is_active"),
    )

    user_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    key_prefix: Mapped[str] = mapped_column(
        String(24), nullable=False, index=True
    )  # e.g., lumo_live_a1b2c3
    key_hash: Mapped[str] = mapped_column(
        String(128), unique=True, nullable=False, index=True
    )
    environment: Mapped[str] = mapped_column(
        String(16), default="live", nullable=False
    )  # live | test
    scopes_json: Mapped[list] = mapped_column(
        JSON, default=list, nullable=False
    )
    rate_limit_rpm: Mapped[int] = mapped_column(
        Integer, default=60, nullable=False
    )
    monthly_token_quota: Mapped[int] = mapped_column(
        Integer, default=500000, nullable=False
    )
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    last_used_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    expires_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    revoked_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )


class ApiUsage(Base, UUIDPrimaryKeyMixin, TimestampMixin):
    __tablename__ = "api_usage"
    __table_args__ = (
        Index("ix_api_usage_key_created", "api_key_id", "created_at"),
    )

    api_key_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("api_keys.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    user_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    endpoint: Mapped[str] = mapped_column(String(128), nullable=False)
    http_method: Mapped[str] = mapped_column(String(16), nullable=False)
    status_code: Mapped[int] = mapped_column(Integer, nullable=False)
    prompt_tokens: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    completion_tokens: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    latency_ms: Mapped[float] = mapped_column(Float, nullable=False)
    ip_address: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)


class UsageLog(Base, UUIDPrimaryKeyMixin, TimestampMixin):
    __tablename__ = "usage_logs"
    __table_args__ = (
        Index("ix_usage_logs_user_module_created", "user_id", "module", "created_at"),
    )

    user_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    module: Mapped[str] = mapped_column(String(32), nullable=False)
    operation: Mapped[str] = mapped_column(String(64), nullable=False)
    model_slug: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    units_consumed: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    tokens_consumed: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    storage_bytes_delta: Mapped[int] = mapped_column(
        Integer, default=0, nullable=False
    )
