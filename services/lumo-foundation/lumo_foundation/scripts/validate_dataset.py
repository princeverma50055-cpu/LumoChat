"""CLI script to validate LUMO Pro dataset manifests, licenses, and raw files."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from lumo_foundation.data import (
    DatasetPolicyError,
    IngestionReport,
    iter_source_documents,
    load_source_specs,
    validate_source_permission,
)
from lumo_foundation.data.manifest import compute_sha256_file


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate LUMO Pro dataset source manifests, permissions, and file integrity."
    )
    parser.add_argument(
        "--manifest",
        required=True,
        type=Path,
        help="Path to dataset sources manifest (.json or .yaml).",
    )
    parser.add_argument(
        "--sample-limit",
        type=int,
        default=50,
        help="Maximum records to sample per source during syntax verification.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        specs, base_dir = load_source_specs(args.manifest)
    except (FileNotFoundError, DatasetPolicyError, ValueError) as exc:
        print(json.dumps({"status": "INVALID", "error": str(exc)}, indent=2))
        return 1

    results: list[dict[str, Any]] = []
    failed = 0

    for spec in specs:
        entry: dict[str, Any] = {
            "source_name": spec.source_name,
            "category": spec.category,
            "license": spec.license,
            "permission_status": spec.permission_status,
        }
        try:
            validate_source_permission(spec)
            resolved = spec.resolved_path(base_dir)
            if not resolved.is_file():
                raise FileNotFoundError(f"File not found: {resolved}")

            rep = IngestionReport(spec.source_name, str(resolved))
            sampled = 0
            for _doc in iter_source_documents(spec, base_dir=base_dir, report=rep, enforce_policy=False):
                sampled += 1
                if sampled >= args.sample_limit:
                    break

            entry.update(
                {
                    "status": "VALID",
                    "resolved_path": str(resolved),
                    "size_bytes": resolved.stat().st_size,
                    "sha256": compute_sha256_file(resolved),
                    "sampled_records": sampled,
                    "corrupt_records_in_sample": rep.corrupt_records,
                }
            )
        except Exception as exc:
            failed += 1
            entry.update({"status": "REJECTED", "error": str(exc)})
        results.append(entry)

    payload = {
        "status": "VALID" if failed == 0 else "FAILED",
        "manifest": str(args.manifest.resolve()),
        "total_sources": len(specs),
        "failed_sources": failed,
        "sources": results,
    }
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
