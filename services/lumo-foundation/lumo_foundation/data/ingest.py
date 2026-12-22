"""Modular streaming dataset ingestion for JSONL, JSON, TXT, CSV, and Parquet."""

from __future__ import annotations

import csv
import hashlib
import json
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from lumo_foundation.data.manifest import DatasetSourceSpec, validate_source_permission


@dataclass
class RawDocument:
    """Single streamed document record emitted by the ingestion layer."""

    doc_id: str
    text: str
    source_name: str
    language: str
    category: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class IngestionReport:
    """Mutable ingestion counters populated as a source file streams."""

    source_name: str
    file_path: str
    records_yielded: int = 0
    corrupt_records: int = 0
    empty_records: int = 0


def _resolve_format(spec: DatasetSourceSpec, path: Path) -> str:
    if spec.file_format != "auto":
        return spec.file_format
    ext = path.suffix.lower().lstrip(".")
    if ext in {"jsonl", "ndjson"}:
        return "jsonl"
    if ext == "json":
        return "json"
    if ext in {"txt", "md"}:
        return "txt"
    if ext == "csv":
        return "csv"
    if ext == "parquet":
        return "parquet"
    raise ValueError(
        f"Cannot infer file_format from extension {path.suffix!r} for source {spec.source_name!r}."
    )


def _make_doc_id(source_name: str, index: int) -> str:
    digest = hashlib.sha256(f"{source_name}:{index}".encode("utf-8")).hexdigest()[:16]
    return f"{source_name}_{index}_{digest}"


def _decode_bytes_strict(raw: bytes) -> str | None:
    try:
        return raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError:
        return None


def iter_source_documents(
    spec: DatasetSourceSpec,
    base_dir: Path | None = None,
    report: IngestionReport | None = None,
    enforce_policy: bool = True,
) -> Iterator[RawDocument]:
    """Stream RawDocument records from a validated dataset source without loading all into RAM."""
    if enforce_policy:
        validate_source_permission(spec)

    path = spec.resolved_path(base_dir)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset file for source {spec.source_name!r} not found: {path}")

    fmt = _resolve_format(spec, path)
    rep = report if report is not None else IngestionReport(spec.source_name, str(path))

    if fmt == "jsonl":
        with path.open("rb") as f:
            for idx, raw_line in enumerate(f):
                line_str = _decode_bytes_strict(raw_line)
                if line_str is None:
                    rep.corrupt_records += 1
                    continue
                stripped = line_str.strip()
                if not stripped:
                    continue
                try:
                    obj = json.loads(stripped)
                except json.JSONDecodeError:
                    rep.corrupt_records += 1
                    continue
                if not isinstance(obj, dict):
                    rep.corrupt_records += 1
                    continue
                text = obj.get(spec.text_field)
                if not isinstance(text, str) or not text.strip():
                    rep.empty_records += 1
                    continue
                rep.records_yielded += 1
                yield RawDocument(
                    doc_id=str(obj.get("id") or _make_doc_id(spec.source_name, idx)),
                    text=text,
                    source_name=spec.source_name,
                    language=str(obj.get("language") or spec.language),
                    category=str(obj.get("category") or spec.category),
                    metadata={"line_index": idx, "origin": spec.origin},
                )
        return

    if fmt == "json":
        raw_bytes = path.read_bytes()
        decoded = _decode_bytes_strict(raw_bytes)
        if decoded is None:
            rep.corrupt_records += 1
            return
        try:
            parsed = json.loads(decoded)
        except json.JSONDecodeError:
            rep.corrupt_records += 1
            return
        items = parsed if isinstance(parsed, list) else [parsed]
        for idx, item in enumerate(items):
            if isinstance(item, dict):
                text = item.get(spec.text_field)
                doc_id = str(item.get("id") or _make_doc_id(spec.source_name, idx))
                lang = str(item.get("language") or spec.language)
                cat = str(item.get("category") or spec.category)
            elif isinstance(item, str):
                text = item
                doc_id = _make_doc_id(spec.source_name, idx)
                lang = spec.language
                cat = spec.category
            else:
                rep.corrupt_records += 1
                continue
            if not isinstance(text, str) or not text.strip():
                rep.empty_records += 1
                continue
            rep.records_yielded += 1
            yield RawDocument(
                doc_id=doc_id,
                text=text,
                source_name=spec.source_name,
                language=lang,
                category=cat,
                metadata={"record_index": idx, "origin": spec.origin},
            )
        return

    if fmt == "txt":
        with path.open("rb") as f:
            buf: list[str] = []
            doc_idx = 0
            for raw_line in f:
                line_str = _decode_bytes_strict(raw_line)
                if line_str is None:
                    rep.corrupt_records += 1
                    continue
                if line_str.strip() == "":
                    if buf:
                        text = "".join(buf).strip()
                        buf = []
                        if text:
                            rep.records_yielded += 1
                            yield RawDocument(
                                doc_id=_make_doc_id(spec.source_name, doc_idx),
                                text=text,
                                source_name=spec.source_name,
                                language=spec.language,
                                category=spec.category,
                                metadata={"block_index": doc_idx, "origin": spec.origin},
                            )
                            doc_idx += 1
                else:
                    buf.append(line_str)
            if buf:
                text = "".join(buf).strip()
                if text:
                    rep.records_yielded += 1
                    yield RawDocument(
                        doc_id=_make_doc_id(spec.source_name, doc_idx),
                        text=text,
                        source_name=spec.source_name,
                        language=spec.language,
                        category=spec.category,
                        metadata={"block_index": doc_idx, "origin": spec.origin},
                    )
        return

    if fmt == "csv":
        with path.open("r", encoding="utf-8", errors="replace", newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames is None or spec.text_field not in reader.fieldnames:
                raise ValueError(
                    f"CSV file {path} is missing required text_field column {spec.text_field!r}."
                )
            for idx, row in enumerate(reader):
                text = row.get(spec.text_field)
                if not isinstance(text, str) or not text.strip():
                    rep.empty_records += 1
                    continue
                rep.records_yielded += 1
                yield RawDocument(
                    doc_id=str(row.get("id") or _make_doc_id(spec.source_name, idx)),
                    text=text,
                    source_name=spec.source_name,
                    language=str(row.get("language") or spec.language),
                    category=str(row.get("category") or spec.category),
                    metadata={"row_index": idx, "origin": spec.origin},
                )
        return

    if fmt == "parquet":
        try:
            import pyarrow.parquet as pq  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "Parquet ingestion requires the optional 'pyarrow' package. "
                "Install it with `pip install pyarrow`."
            ) from exc

        pf = pq.ParquetFile(path)
        global_idx = 0
        for batch in pf.iter_batches(batch_size=1024, columns=[spec.text_field]):
            col = batch.column(spec.text_field).to_pylist()
            for text in col:
                if not isinstance(text, str) or not text.strip():
                    rep.empty_records += 1
                    global_idx += 1
                    continue
                rep.records_yielded += 1
                yield RawDocument(
                    doc_id=_make_doc_id(spec.source_name, global_idx),
                    text=text,
                    source_name=spec.source_name,
                    language=spec.language,
                    category=spec.category,
                    metadata={"row_index": global_idx, "origin": spec.origin},
                )
                global_idx += 1
        return

    raise ValueError(f"Unsupported file format: {fmt!r}")
