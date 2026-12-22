"""End-to-end corpus preparation, memory-mapped token shards, and PyTorch DataLoaders."""

from __future__ import annotations

import array
import hashlib
import json
from collections import Counter
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, IterableDataset

from lumo_foundation.data.clean import CleaningConfig, clean_document
from lumo_foundation.data.deduplicate import (
    ContaminationGuard,
    ExactDeduplicator,
    MinHashNearDeduplicator,
)
from lumo_foundation.data.ingest import IngestionReport, iter_source_documents
from lumo_foundation.data.manifest import (
    PROCESSING_VERSION,
    DatasetManifestEntry,
    DatasetMixtureConfig,
    DatasetSourceSpec,
    SplitManifest,
    compute_sha256_file,
    validate_source_permission,
)
from lumo_foundation.data.quality_filter import QualityConfig, assess_quality
from lumo_foundation.tokenizer import LumoTokenizer


@dataclass
class PreparationConfig:
    """Configuration for deterministic dataset preparation and tokenization."""

    mixture: DatasetMixtureConfig = field(default_factory=DatasetMixtureConfig)
    cleaning: CleaningConfig = field(default_factory=CleaningConfig)
    quality: QualityConfig = field(default_factory=QualityConfig)
    enable_near_dedup: bool = True
    near_dedup_threshold: float = 0.80
    contamination_ngram_size: int = 10
    processing_version: str = PROCESSING_VERSION


@dataclass(frozen=True)
class PreparationSummary:
    processed_dir: Path
    tokenized_dir: Path
    dataset_manifest_path: Path
    split_manifest_path: Path
    total_sources: int
    total_kept_documents: int
    total_tokens: int
    exact_duplicates_dropped: int
    near_duplicates_dropped: int
    contaminated_blocked: int

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        for k in ("processed_dir", "tokenized_dir", "dataset_manifest_path", "split_manifest_path"):
            data[k] = str(data[k])
        return data


def _assign_deterministic_split(
    doc_key: str,
    seed: int,
    train_ratio: float,
    val_ratio: float,
) -> str:
    """Assign each document deterministically to train, validation, or test via SHA-256."""
    digest = hashlib.sha256(f"{seed}:{doc_key}".encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:8], "big") / float(1 << 64)
    if bucket < train_ratio:
        return "train"
    if bucket < (train_ratio + val_ratio):
        return "validation"
    return "test"


class _BinaryTokenShardWriter:
    """Streams uint32 token IDs directly to disk without holding entire corpus in RAM."""

    def __init__(self, bin_path: Path, doc_sep_token_id: int) -> None:
        self.bin_path = bin_path
        self.doc_sep_token_id = doc_sep_token_id
        self.bin_path.parent.mkdir(parents=True, exist_ok=True)
        self._fp = self.bin_path.open("wb")
        self.token_count = 0
        self.document_count = 0

    def write_document_tokens(self, token_ids: list[int]) -> None:
        if not token_ids:
            return
        buf = array.array("I")
        if self.document_count > 0:
            buf.append(self.doc_sep_token_id)
        buf.extend(token_ids)
        buf.tofile(self._fp)
        self.token_count += len(buf)
        self.document_count += 1

    def close(self) -> None:
        self._fp.close()


def prepare_tokenized_corpus(
    source_specs: list[DatasetSourceSpec],
    tokenizer: LumoTokenizer,
    processed_dir: str | Path,
    tokenized_dir: str | Path,
    base_dir: Path | None = None,
    config: PreparationConfig | None = None,
    held_out_eval_paths: list[Path] | None = None,
) -> PreparationSummary:
    """Run the full A–Z dataset pipeline: policy check, clean, quality, dedup, split, tokenize."""
    cfg = config or PreparationConfig()
    cfg.mixture.validate()

    # Validate every source policy up-front before touching output files
    for spec in source_specs:
        validate_source_permission(spec)

    proc_dir = Path(processed_dir).resolve()
    tok_dir = Path(tokenized_dir).resolve()
    proc_dir.mkdir(parents=True, exist_ok=True)
    tok_dir.mkdir(parents=True, exist_ok=True)

    exact_dedup = ExactDeduplicator()
    near_dedup = (
        MinHashNearDeduplicator(jaccard_threshold=cfg.near_dedup_threshold)
        if cfg.enable_near_dedup
        else None
    )
    contamination_guard = ContaminationGuard(ngram_size=cfg.contamination_ngram_size)

    if held_out_eval_paths:
        for eval_path in held_out_eval_paths:
            if not eval_path.is_file():
                continue
            if eval_path.suffix.lower() == ".jsonl":
                with eval_path.open("r", encoding="utf-8", errors="ignore") as ef:
                    for line in ef:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            obj = json.loads(line)
                            if isinstance(obj, dict) and isinstance(obj.get("text"), str):
                                contamination_guard.register_eval_document(obj["text"])
                        except json.JSONDecodeError:
                            continue
            else:
                contamination_guard.register_eval_document(
                    eval_path.read_text(encoding="utf-8", errors="ignore")
                )

    split_names = ("train", "validation", "test")
    jsonl_handles = {
        s: (proc_dir / f"{s}.jsonl").open("w", encoding="utf-8") for s in split_names
    }
    shard_writers = {
        s: _BinaryTokenShardWriter(tok_dir / f"{s}.bin", tokenizer.doc_sep_token_id)
        for s in split_names
    }

    manifest_entries: list[DatasetManifestEntry] = []
    category_counts: Counter[str] = Counter()
    total_kept_docs = 0

    try:
        for spec in source_specs:
            resolved_path = spec.resolved_path(base_dir)
            src_hash = compute_sha256_file(resolved_path)
            src_size = resolved_path.stat().st_size
            ing_report = IngestionReport(spec.source_name, str(resolved_path))
            rejection_counts: Counter[str] = Counter()
            quality_scores: list[float] = []
            kept_for_source = 0

            for raw_doc in iter_source_documents(spec, base_dir=base_dir, report=ing_report, enforce_policy=False):
                cleaned, clean_reason = clean_document(raw_doc, cfg.cleaning)
                if cleaned is None:
                    rejection_counts[clean_reason or "cleaning_rejected"] += 1
                    continue

                qa = assess_quality(cleaned, cfg.quality)
                if not qa.passed:
                    rejection_counts[qa.reason or "quality_rejected"] += 1
                    continue

                if exact_dedup.is_duplicate_or_add(cleaned.text):
                    rejection_counts["exact_duplicate"] += 1
                    continue

                if near_dedup is not None and near_dedup.is_near_duplicate_or_add(cleaned.text):
                    rejection_counts["near_duplicate"] += 1
                    continue

                if contamination_guard.is_contaminated(cleaned.text):
                    rejection_counts["eval_contaminated"] += 1
                    continue

                split = _assign_deterministic_split(
                    doc_key=f"{cleaned.source_name}:{exact_dedup.compute_hash(cleaned.text)}",
                    seed=cfg.mixture.seed,
                    train_ratio=cfg.mixture.train_ratio,
                    val_ratio=cfg.mixture.val_ratio,
                )

                record_out = {
                    "doc_id": cleaned.doc_id,
                    "source_name": cleaned.source_name,
                    "category": cleaned.category,
                    "language": cleaned.detected_language,
                    "quality_score": qa.score,
                    "pii_redactions": cleaned.pii_redactions,
                    "text": cleaned.text,
                }
                jsonl_handles[split].write(json.dumps(record_out, ensure_ascii=False) + "\n")

                token_ids = tokenizer.encode(cleaned.text, add_bos=True, add_eos=True)
                shard_writers[split].write_document_tokens(token_ids)

                quality_scores.append(qa.score)
                kept_for_source += 1
                total_kept_docs += 1
                category_counts[cleaned.category] += 1

            mean_q = round(sum(quality_scores) / len(quality_scores), 4) if quality_scores else 0.0
            exclusion_reason = None if kept_for_source > 0 else "all_records_filtered"
            manifest_entries.append(
                DatasetManifestEntry(
                    source_name=spec.source_name,
                    origin=spec.origin,
                    license=spec.license,
                    permission_status=spec.permission_status,
                    language=spec.language,
                    category=spec.category,
                    collection_date=spec.collection_date,
                    processing_version=cfg.processing_version,
                    content_hash=src_hash,
                    dataset_size_bytes=src_size,
                    record_count=ing_report.records_yielded,
                    kept_record_count=kept_for_source,
                    mean_quality_score=mean_q,
                    exclusion_reason=exclusion_reason,
                    rejection_breakdown=dict(rejection_counts),
                )
            )
    finally:
        for h in jsonl_handles.values():
            h.close()
        for w in shard_writers.values():
            w.close()

    # Write per-split shard metadata for memory-mapped loading
    split_files_meta: dict[str, dict[str, Any]] = {}
    for s in split_names:
        bin_path = tok_dir / f"{s}.bin"
        meta_path = tok_dir / f"{s}.meta.json"
        bin_hash = compute_sha256_file(bin_path)
        meta_payload = {
            "split": s,
            "dtype": "uint32",
            "token_count": shard_writers[s].token_count,
            "document_count": shard_writers[s].document_count,
            "vocab_size": tokenizer.vocab_size,
            "doc_sep_token_id": tokenizer.doc_sep_token_id,
            "bos_token_id": tokenizer.bos_token_id,
            "eos_token_id": tokenizer.eos_token_id,
            "pad_token_id": tokenizer.pad_token_id,
            "tokenizer_version": tokenizer.tokenizer_version,
            "tokenizer_sha256": tokenizer.master_sha256,
            "bin_sha256": bin_hash,
            "bin_filename": bin_path.name,
        }
        meta_path.write_text(json.dumps(meta_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        split_files_meta[s] = {
            "processed_jsonl": str(proc_dir / f"{s}.jsonl"),
            "tokenized_bin": str(bin_path),
            "tokenized_meta": str(meta_path),
            "bin_sha256": bin_hash,
            "token_count": shard_writers[s].token_count,
            "document_count": shard_writers[s].document_count,
        }

    dataset_manifest_path = proc_dir / "dataset_manifest.json"
    dataset_manifest_path.write_text(
        json.dumps(
            {
                "processing_version": cfg.processing_version,
                "tokenizer_version": tokenizer.tokenizer_version,
                "tokenizer_sha256": tokenizer.master_sha256,
                "mixture": cfg.mixture.to_dict(),
                "sources": [e.to_dict() for e in manifest_entries],
                "deduplication": {
                    "exact_duplicates_dropped": exact_dedup.duplicates_dropped,
                    "near_duplicates_dropped": near_dedup.near_duplicates_dropped if near_dedup else 0,
                    "contaminated_blocked": contamination_guard.contaminated_blocked,
                },
            },
            indent=2,
            ensure_ascii=False,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    split_manifest = SplitManifest(
        processing_version=cfg.processing_version,
        seed=cfg.mixture.seed,
        tokenizer_version=tokenizer.tokenizer_version,
        tokenizer_sha256=tokenizer.master_sha256,
        train_documents=shard_writers["train"].document_count,
        validation_documents=shard_writers["validation"].document_count,
        test_documents=shard_writers["test"].document_count,
        train_tokens=shard_writers["train"].token_count,
        validation_tokens=shard_writers["validation"].token_count,
        test_tokens=shard_writers["test"].token_count,
        category_distribution=dict(category_counts),
        split_files=split_files_meta,
    )
    split_manifest_path = split_manifest.save(tok_dir / "split_manifest.json")

    total_tokens = sum(w.token_count for w in shard_writers.values())
    return PreparationSummary(
        processed_dir=proc_dir,
        tokenized_dir=tok_dir,
        dataset_manifest_path=dataset_manifest_path,
        split_manifest_path=split_manifest_path,
        total_sources=len(source_specs),
        total_kept_documents=total_kept_docs,
        total_tokens=total_tokens,
        exact_duplicates_dropped=exact_dedup.duplicates_dropped,
        near_duplicates_dropped=near_dedup.near_duplicates_dropped if near_dedup else 0,
        contaminated_blocked=contamination_guard.contaminated_blocked,
    )


def _compute_document_ids(token_ids: np.ndarray, doc_sep_token_id: int) -> np.ndarray:
    """Assign monotonically increasing document IDs across `<|doc_sep|>` boundaries."""
    is_sep = (token_ids == doc_sep_token_id).astype(np.int64)
    return np.cumsum(is_sep)


class LumoMemmapTokenDataset(Dataset[dict[str, torch.Tensor]]):
    """Memory-mapped fixed-window causal LM dataset backed by uint32 .bin shards.

    Does not load the full corpus into RAM; reads windows on demand via numpy.memmap.
    Emits `document_ids` so packed sequences never attend across `<|doc_sep|>` boundaries.
    """

    def __init__(
        self,
        meta_path: str | Path,
        seq_len: int,
        stride: int | None = None,
        return_document_ids: bool = True,
    ) -> None:
        if seq_len < 2:
            raise ValueError(f"seq_len must be >= 2, got {seq_len}.")
        self.meta_path = Path(meta_path).resolve()
        if not self.meta_path.is_file():
            raise FileNotFoundError(f"Token shard metadata not found: {self.meta_path}")

        self.meta: dict[str, Any] = json.loads(self.meta_path.read_text(encoding="utf-8"))
        self.bin_path = (self.meta_path.parent / self.meta["bin_filename"]).resolve()
        if not self.bin_path.is_file():
            raise FileNotFoundError(f"Token binary shard not found: {self.bin_path}")

        self.token_count = int(self.meta["token_count"])
        self.doc_sep_token_id = int(self.meta["doc_sep_token_id"])
        self.pad_token_id = int(self.meta["pad_token_id"])
        self.seq_len = seq_len
        self.stride = stride if stride is not None else seq_len
        if self.stride <= 0:
            raise ValueError(f"stride must be > 0, got {self.stride}.")
        self.return_document_ids = return_document_ids

        self._mmap: np.memmap | None = None
        if self.token_count >= self.seq_len:
            self._num_samples = 1 + (self.token_count - self.seq_len) // self.stride
        elif self.token_count >= 2:
            # Tiny split fallback: yield 1 padded sequence so tiny tests/val sets still work
            self._num_samples = 1
        else:
            self._num_samples = 0

    def _get_mmap(self) -> np.memmap:
        if self._mmap is None:
            self._mmap = np.memmap(self.bin_path, dtype=np.uint32, mode="r", shape=(self.token_count,))
        return self._mmap

    def __len__(self) -> int:
        return self._num_samples

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        if index < 0 or index >= self._num_samples:
            raise IndexError(f"Sample index {index} out of range [0, {self._num_samples}).")

        mm = self._get_mmap()
        start = index * self.stride
        end = min(start + self.seq_len, self.token_count)
        window = np.array(mm[start:end], dtype=np.int64)
        valid_len = len(window)

        if valid_len < self.seq_len:
            pad_len = self.seq_len - valid_len
            input_arr = np.concatenate(
                [window, np.full(pad_len, self.pad_token_id, dtype=np.int64)]
            )
            labels_arr = np.concatenate([window, np.full(pad_len, -100, dtype=np.int64)])
            mask_arr = np.concatenate(
                [np.ones(valid_len, dtype=np.int64), np.zeros(pad_len, dtype=np.int64)]
            )
        else:
            input_arr = window
            labels_arr = window.copy()
            mask_arr = np.ones(self.seq_len, dtype=np.int64)

        sample: dict[str, torch.Tensor] = {
            "input_ids": torch.from_numpy(input_arr),
            "labels": torch.from_numpy(labels_arr),
            "attention_mask": torch.from_numpy(mask_arr),
        }
        if self.return_document_ids:
            doc_ids = _compute_document_ids(input_arr, self.doc_sep_token_id)
            sample["document_ids"] = torch.from_numpy(doc_ids)
        return sample


class LumoStreamingTokenDataset(IterableDataset[dict[str, torch.Tensor]]):
    """Chunked streaming IterableDataset over one or more tokenized binary shards."""

    def __init__(
        self,
        meta_paths: list[str | Path],
        seq_len: int,
        return_document_ids: bool = True,
    ) -> None:
        super().__init__()
        self.meta_paths = [Path(p).resolve() for p in meta_paths]
        self.seq_len = seq_len
        self.return_document_ids = return_document_ids

    def __iter__(self) -> Iterator[dict[str, torch.Tensor]]:
        worker_info = torch.utils.data.get_worker_info()
        paths = self.meta_paths
        if worker_info is not None:
            paths = paths[worker_info.id :: worker_info.num_workers]

        for meta_path in paths:
            ds = LumoMemmapTokenDataset(
                meta_path=meta_path,
                seq_len=self.seq_len,
                stride=self.seq_len,
                return_document_ids=self.return_document_ids,
            )
            for idx in range(len(ds)):
                yield ds[idx]


def create_pretraining_dataloaders(
    tokenized_dir: str | Path,
    seq_len: int,
    batch_size: int,
    num_workers: int = 0,
    seed: int = 42,
    pin_memory: bool = False,
) -> tuple[DataLoader[dict[str, torch.Tensor]], DataLoader[dict[str, torch.Tensor]] | None]:
    """Create deterministic train and optional validation DataLoaders from tokenized shards."""
    root = Path(tokenized_dir).resolve()
    train_meta = root / "train.meta.json"
    val_meta = root / "validation.meta.json"

    train_ds = LumoMemmapTokenDataset(meta_path=train_meta, seq_len=seq_len)
    if len(train_ds) == 0:
        raise ValueError(f"Training token shard at {train_meta} produced 0 sequences.")

    generator = torch.Generator()
    generator.manual_seed(seed)

    train_loader: DataLoader[dict[str, torch.Tensor]] = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        generator=generator,
        drop_last=False,
    )

    val_loader: DataLoader[dict[str, torch.Tensor]] | None = None
    if val_meta.is_file():
        val_ds = LumoMemmapTokenDataset(meta_path=val_meta, seq_len=seq_len)
        if len(val_ds) > 0:
            val_loader = DataLoader(
                val_ds,
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=pin_memory,
                drop_last=False,
            )

    return train_loader, val_loader
