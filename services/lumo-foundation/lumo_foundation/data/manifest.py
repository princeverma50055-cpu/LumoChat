"""Dataset provenance schemas, license governance, mixture config, and split manifests."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml

PROCESSING_VERSION = "lumo-data-v1"

DATASET_CATEGORIES: tuple[str, ...] = (
    "general_knowledge",
    "educational",
    "mathematics",
    "science",
    "programming",
    "software_engineering",
    "hindi",
    "english",
    "hinglish",
    "reasoning",
    "technical_docs",
    "conversation",
)

PermissionStatus = Literal[
    "approved",
    "explicit_review_approved",
    "pending",
    "rejected",
    "unknown",
]

DISALLOWED_LICENSES = {
    "",
    "unknown",
    "unverified",
    "proprietary",
    "all-rights-reserved",
    "none",
    "n/a",
}


class DatasetPolicyError(ValueError):
    """Raised when a dataset violates license, provenance, or permission policy."""


@dataclass
class DatasetSourceSpec:
    """Input specification for a single approved raw dataset source."""

    source_name: str
    origin: str
    license: str
    permission_status: PermissionStatus
    language: str
    category: str
    collection_date: str
    file_path: str
    file_format: Literal["auto", "jsonl", "json", "txt", "csv", "parquet"] = "auto"
    text_field: str = "text"
    reviewer: str | None = None
    notes: str = ""

    def resolved_path(self, base_dir: Path | None = None) -> Path:
        raw_path = Path(self.file_path)
        if raw_path.is_absolute() or base_dir is None:
            return raw_path.resolve()
        return (base_dir / raw_path).resolve()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def validate_source_permission(spec: DatasetSourceSpec) -> None:
    """Enforce mandatory license and provenance approval before ingestion."""
    if not spec.source_name.strip():
        raise DatasetPolicyError("Dataset source_name must be non-empty.")
    if not spec.origin.strip():
        raise DatasetPolicyError(f"Dataset {spec.source_name!r} is missing source origin/URL.")
    if not spec.collection_date.strip():
        raise DatasetPolicyError(f"Dataset {spec.source_name!r} is missing collection_date.")
    if spec.category not in DATASET_CATEGORIES:
        raise DatasetPolicyError(
            f"Dataset {spec.source_name!r} has invalid category {spec.category!r}. "
            f"Valid categories: {list(DATASET_CATEGORIES)}"
        )

    norm_license = spec.license.strip().lower()
    if spec.permission_status == "explicit_review_approved":
        if not spec.reviewer or not spec.reviewer.strip():
            raise DatasetPolicyError(
                f"Dataset {spec.source_name!r} has permission_status='explicit_review_approved' "
                "but no authorized reviewer is recorded."
            )
        if not norm_license:
            raise DatasetPolicyError(
                f"Dataset {spec.source_name!r} must still document its license/review basis."
            )
        return

    if spec.permission_status != "approved":
        raise DatasetPolicyError(
            f"Dataset {spec.source_name!r} rejected: permission_status={spec.permission_status!r} "
            "(must be 'approved' or 'explicit_review_approved')."
        )

    if norm_license in DISALLOWED_LICENSES:
        raise DatasetPolicyError(
            f"Dataset {spec.source_name!r} rejected: license={spec.license!r} is unknown or disallowed "
            "without explicit authorized review."
        )


@dataclass
class DatasetManifestEntry:
    """Recorded provenance and quality telemetry for a processed dataset source."""

    source_name: str
    origin: str
    license: str
    permission_status: str
    language: str
    category: str
    collection_date: str
    processing_version: str
    content_hash: str
    dataset_size_bytes: int
    record_count: int
    kept_record_count: int
    mean_quality_score: float
    exclusion_reason: str | None = None
    rejection_breakdown: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DatasetMixtureConfig:
    """Configurable sampling mixture across the 12 dataset partitions and split ratios."""

    seed: int = 42
    train_ratio: float = 0.90
    val_ratio: float = 0.05
    test_ratio: float = 0.05
    category_weights: dict[str, float] = field(
        default_factory=lambda: {cat: 1.0 for cat in DATASET_CATEGORIES}
    )

    def validate(self) -> None:
        if self.train_ratio <= 0.0 or self.val_ratio < 0.0 or self.test_ratio < 0.0:
            raise ValueError("Split ratios must be non-negative and train_ratio must be > 0.")
        total = self.train_ratio + self.val_ratio + self.test_ratio
        if abs(total - 1.0) > 1e-6:
            raise ValueError(
                f"train_ratio + val_ratio + test_ratio must sum to 1.0, got {total:.6f}."
            )
        for cat, weight in self.category_weights.items():
            if cat not in DATASET_CATEGORIES:
                raise ValueError(f"Unknown category in category_weights: {cat!r}")
            if weight < 0.0:
                raise ValueError(f"Category weight for {cat!r} must be >= 0.0, got {weight}.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SplitManifest:
    """Deterministic record of train/validation/test split hashes and token counts."""

    processing_version: str
    seed: int
    tokenizer_version: str
    tokenizer_sha256: str
    train_documents: int
    validation_documents: int
    test_documents: int
    train_tokens: int
    validation_tokens: int
    test_tokens: int
    category_distribution: dict[str, int]
    split_files: dict[str, dict[str, Any]]
    manifest_sha256: str = ""

    def finalize_hash(self) -> str:
        payload = self.to_dict()
        payload.pop("manifest_sha256", None)
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        self.manifest_sha256 = hashlib.sha256(canonical).hexdigest()
        return self.manifest_sha256

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> Path:
        if not self.manifest_sha256:
            self.finalize_hash()
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return out


def compute_sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_source_specs(manifest_path: str | Path) -> tuple[list[DatasetSourceSpec], Path]:
    """Load and structurally validate DatasetSourceSpec entries from JSON or YAML."""
    src = Path(manifest_path).resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Dataset source manifest not found: {src}")

    raw_text = src.read_text(encoding="utf-8")
    parsed = (
        yaml.safe_load(raw_text)
        if src.suffix.lower() in {".yml", ".yaml"}
        else json.loads(raw_text)
    )

    raw_entries = parsed.get("sources") if isinstance(parsed, dict) else parsed
    if not isinstance(raw_entries, list) or not raw_entries:
        raise DatasetPolicyError(f"Manifest {src} must contain a non-empty list of dataset sources.")

    specs: list[DatasetSourceSpec] = []
    seen_names: set[str] = set()
    for item in raw_entries:
        if not isinstance(item, dict):
            raise DatasetPolicyError(f"Invalid source entry in {src}: expected object, got {type(item).__name__}")
        spec = DatasetSourceSpec(**item)
        if spec.source_name in seen_names:
            raise DatasetPolicyError(f"Duplicate source_name {spec.source_name!r} in manifest {src}.")
        seen_names.add(spec.source_name)
        specs.append(spec)

    return specs, src.parent
