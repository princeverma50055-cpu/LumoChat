"""
LUMO Platform — Cross-Dialect pgvector SQLAlchemy Column Type
Parent Organization: ProjectX Hub (https://projectxhub.in)
Founder & Owner: Prince Verma

Uses native PostgreSQL `VECTOR(dim)` via `pgvector.sqlalchemy.Vector` when running
against PostgreSQL, and transparently serializes `List[float]` as JSON when running
isolated unit tests on SQLite.
"""

from __future__ import annotations

from typing import Any, List, Optional

from sqlalchemy import JSON
from sqlalchemy.engine import Dialect
from sqlalchemy.types import TypeDecorator

try:
    from pgvector.sqlalchemy import Vector as PgVector
except ImportError:  # pragma: no cover
    PgVector = None


class EmbeddingVector(TypeDecorator):
    """Dialect-aware vector column type (`VECTOR(dim)` on PostgreSQL, `JSON` on SQLite)."""

    impl = JSON
    cache_ok = True

    def __init__(self, dimensions: int = 384, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.dimensions = dimensions

    def load_dialect_impl(self, dialect: Dialect) -> Any:
        if dialect.name == "postgresql" and PgVector is not None:
            return dialect.type_descriptor(PgVector(self.dimensions))
        return dialect.type_descriptor(JSON())

    def process_bind_param(
        self, value: Optional[List[float]], dialect: Dialect
    ) -> Any:
        if value is None:
            return None
        if len(value) != self.dimensions:
            raise ValueError(
                f"Embedding vector length mismatch: expected {self.dimensions}, got {len(value)}."
            )
        return [float(x) for x in value]

    def process_result_value(
        self, value: Any, dialect: Dialect
    ) -> Optional[List[float]]:
        if value is None:
            return None
        if hasattr(value, "tolist"):
            return [float(x) for x in value.tolist()]
        return [float(x) for x in value]
