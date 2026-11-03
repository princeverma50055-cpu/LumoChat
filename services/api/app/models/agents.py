"""
LUMO Platform — LUMO AGENTS Tasks, Runs & User Tool Permissions Models
Parent Organization: ProjectX Hub (https://projectxhub.in)
Founder & Owner: Prince Verma
"""

from __future__ import annotations

import enum
import uuid
from datetime import datetime
from typing import Optional

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Enum,
    ForeignKey,
    Index,
    String,
    Text,
    UniqueConstraint,
    Uuid,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, TimestampMixin, UUIDPrimaryKeyMixin


class AgentTaskStatus(str, enum.Enum):
    PLANNED = "PLANNED"
    AWAITING_USER_APPROVAL = "AWAITING_USER_APPROVAL"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    CANCELED = "CANCELED"
    FAILED = "FAILED"


class ToolPermissionPolicy(str, enum.Enum):
    ALWAYS_ASK = "ALWAYS_ASK"
    ALLOW = "ALLOW"
    DENY = "DENY"


class AgentTask(Base, UUIDPrimaryKeyMixin, TimestampMixin):
    __tablename__ = "agent_tasks"
    __table_args__ = (
        Index("ix_agent_tasks_user_status", "user_id", "status"),
    )

    user_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    title: Mapped[str] = mapped_column(String(200), nullable=False)
    goal_prompt: Mapped[str] = mapped_column(Text, nullable=False)
    plan_steps_json: Mapped[list] = mapped_column(
        JSON, default=list, nullable=False
    )
    status: Mapped[AgentTaskStatus] = mapped_column(
        Enum(AgentTaskStatus, name="agent_task_status_enum"),
        default=AgentTaskStatus.PLANNED,
        nullable=False,
    )
    requires_approval: Mapped[bool] = mapped_column(
        Boolean, default=True, nullable=False
    )
    approved_by_user: Mapped[bool] = mapped_column(
        Boolean, default=False, nullable=False
    )


class AgentRun(Base, UUIDPrimaryKeyMixin, TimestampMixin):
    __tablename__ = "agent_runs"

    task_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("agent_tasks.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    user_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    tool_name: Mapped[str] = mapped_column(String(80), nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    execution_logs_json: Mapped[list] = mapped_column(
        JSON, default=list, nullable=False
    )
    result_summary: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    completed_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )


class ToolPermission(Base, UUIDPrimaryKeyMixin, TimestampMixin):
    __tablename__ = "tool_permissions"
    __table_args__ = (
        UniqueConstraint("user_id", "tool_name", name="uq_user_tool_permission"),
    )

    user_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    tool_name: Mapped[str] = mapped_column(String(80), nullable=False)
    policy: Mapped[ToolPermissionPolicy] = mapped_column(
        Enum(ToolPermissionPolicy, name="tool_permission_policy_enum"),
        default=ToolPermissionPolicy.ALWAYS_ASK,
        nullable=False,
    )
