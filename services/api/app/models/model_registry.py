"""
LUMO Platform — Self-Hosted AI Model Registry, Versions, Tasks & Metrics Models
Parent Organization: ProjectX Hub (https://projectxhub.in)
Founder & Owner: Prince Verma

Clearly distinguishes self-hosted open-weight checkpoints from original LUMO-trained models.
"""

from __future__ import annotations

import enum
import uuid
from typing import List, Optional

from sqlalchemy import (
    Boolean,
    Enum,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    Uuid,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, TimestampMixin, UUIDPrimaryKeyMixin


class ModelOriginType(str, enum.Enum):
    SELF_HOSTED_OPEN_WEIGHT = "SELF_HOSTED_OPEN_WEIGHT"
    LUMO_ORIGINAL_FOUNDATION = "LUMO_ORIGINAL_FOUNDATION"


class InferenceEngineType(str, enum.Enum):
    LLAMA_CPP = "llama_cpp"
    OLLAMA = "ollama"
    VLLM = "vllm"
    WHISPER_CPP = "whisper_cpp"
    PIPER_TTS = "piper_tts"


class ModelHealthStatus(str, enum.Enum):
    READY = "READY"
    LOADING = "LOADING"
    UNAVAILABLE = "UNAVAILABLE"
    NOT_CONFIGURED = "MODEL NOT CONFIGURED"


class ModelTaskCapability(str, enum.Enum):
    CHAT = "CHAT"
    CODE = "CODE"
    EMBEDDING = "EMBEDDING"
    RERANKING = "RERANKING"
    VISION = "VISION"
    OCR = "OCR"
    STT = "STT"
    TTS = "TTS"


class AIModel(Base, UUIDPrimaryKeyMixin, TimestampMixin):
    __tablename__ = "models"

    slug: Mapped[str] = mapped_column(
        String(128), unique=True, index=True, nullable=False
    )
    display_name: Mapped[str] = mapped_column(String(160), nullable=False)
    family: Mapped[str] = mapped_column(String(80), nullable=False)
    origin_type: Mapped[ModelOriginType] = mapped_column(
        Enum(ModelOriginType, name="model_origin_type_enum"),
        default=ModelOriginType.SELF_HOSTED_OPEN_WEIGHT,
        nullable=False,
    )
    engine_type: Mapped[InferenceEngineType] = mapped_column(
        Enum(InferenceEngineType, name="inference_engine_type_enum"),
        default=InferenceEngineType.LLAMA_CPP,
        nullable=False,
    )
    license_name: Mapped[str] = mapped_column(String(120), nullable=False)
    commercial_use_allowed: Mapped[bool] = mapped_column(
        Boolean, default=True, nullable=False
    )
    context_window_tokens: Mapped[int] = mapped_column(
        Integer, default=8192, nullable=False
    )
    health_status: Mapped[ModelHealthStatus] = mapped_column(
        Enum(ModelHealthStatus, name="model_health_status_enum"),
        default=ModelHealthStatus.NOT_CONFIGURED,
        nullable=False,
    )
    is_enabled: Mapped[bool] = mapped_column(
        Boolean, default=True, nullable=False
    )
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    versions: Mapped[List["ModelVersion"]] = relationship(
        "ModelVersion",
        back_populates="model",
        cascade="all, delete-orphan",
        lazy="selectin",
    )
    tasks: Mapped[List["ModelTask"]] = relationship(
        "ModelTask",
        back_populates="model",
        cascade="all, delete-orphan",
        lazy="selectin",
    )
    metrics: Mapped[List["ModelMetric"]] = relationship(
        "ModelMetric",
        back_populates="model",
        cascade="all, delete-orphan",
    )


class ModelVersion(Base, UUIDPrimaryKeyMixin, TimestampMixin):
    __tablename__ = "model_versions"
    __table_args__ = (
        UniqueConstraint("model_id", "version_tag", name="uq_model_version_tag"),
    )

    model_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("models.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    version_tag: Mapped[str] = mapped_column(String(64), nullable=False)
    quantization: Mapped[str] = mapped_column(String(32), nullable=False)
    weights_filename: Mapped[str] = mapped_column(String(256), nullable=False)
    sha256_checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    file_size_bytes: Mapped[int] = mapped_column(Integer, nullable=False)
    min_ram_mb: Mapped[int] = mapped_column(Integer, nullable=False)
    min_vram_mb: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)

    model: Mapped["AIModel"] = relationship("AIModel", back_populates="versions")


class ModelTask(Base, UUIDPrimaryKeyMixin, TimestampMixin):
    __tablename__ = "model_tasks"
    __table_args__ = (
        UniqueConstraint("model_id", "capability", name="uq_model_task_capability"),
    )

    model_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("models.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    capability: Mapped[ModelTaskCapability] = mapped_column(
        Enum(ModelTaskCapability, name="model_task_capability_enum"),
        nullable=False,
    )
    priority: Mapped[int] = mapped_column(Integer, default=10, nullable=False)

    model: Mapped["AIModel"] = relationship("AIModel", back_populates="tasks")


class ModelMetric(Base, UUIDPrimaryKeyMixin, TimestampMixin):
    __tablename__ = "model_metrics"
    __table_args__ = (
        Index("ix_model_metrics_model_created", "model_id", "created_at"),
    )

    model_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("models.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    request_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    time_to_first_token_ms: Mapped[float] = mapped_column(Float, nullable=False)
    tokens_per_second: Mapped[float] = mapped_column(Float, nullable=False)
    total_latency_ms: Mapped[float] = mapped_column(Float, nullable=False)
    queue_wait_ms: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    prompt_tokens: Mapped[int] = mapped_column(Integer, nullable=False)
    completion_tokens: Mapped[int] = mapped_column(Integer, nullable=False)
    succeeded: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    error_code: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)

    model: Mapped["AIModel"] = relationship("AIModel", back_populates="metrics")
