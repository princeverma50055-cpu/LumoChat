#!/usr/bin/env python3
"""
LUMO Platform — Phase 0 Automated Foundation Acceptance Test Suite
Parent Organization: ProjectX Hub (https://projectxhub.in)
Founder & Owner: Prince Verma

Verifies that all Phase 0 deliverables, governance documents, configurations,
and security guardrails exist and pass strict content validation.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]

EXPECTED_PHASE0_FILES: Tuple[str, ...] = (
    ".gitignore",
    ".editorconfig",
    ".env.example",
    "LICENSE",
    "README.md",
    "SECURITY.md",
    "CONTRIBUTING.md",
    "CHANGELOG.md",
    "ARCHITECTURE.md",
    "DECISIONS.md",
    "PROJECT_STATUS.md",
    "FILE_INVENTORY.md",
    "IMPLEMENTATION_CHECKLIST.md",
    "package.json",
    "tsconfig.base.json",
    "docker-compose.yml",
    "infra/docker/postgres/init-db.sql",
    "scripts/setup/validate_env.py",
    "scripts/health/check_foundation.py",
    ".github/workflows/ci.yml",
)


def assert_all_files_exist(failures: List[str]) -> None:
    for rel_path in EXPECTED_PHASE0_FILES:
        full_path = REPO_ROOT / rel_path
        if not full_path.exists() or not full_path.is_file():
            failures.append(f"Missing required Phase 0 file: {rel_path}")
        elif full_path.stat().st_size == 0:
            failures.append(f"File is empty (strictly prohibited): {rel_path}")


def assert_brand_and_ownership(failures: List[str]) -> None:
    readme_text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    license_text = (REPO_ROOT / "LICENSE").read_text(encoding="utf-8")
    required_terms = ("LUMO", "ProjectX Hub", "Prince Verma", "https://projectxhub.in")
    for term in required_terms:
        if term not in readme_text:
            failures.append(f"README.md missing required ownership term: '{term}'")
        if term not in license_text:
            failures.append(f"LICENSE missing required ownership term: '{term}'")


def assert_json_configs_valid(failures: List[str]) -> None:
    for json_file in ("package.json", "tsconfig.base.json"):
        path = REPO_ROOT / json_file
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if json_file == "package.json" and data.get("name") != "lumo-platform":
                failures.append("package.json name must be 'lumo-platform'.")
        except Exception as exc:
            failures.append(f"Invalid JSON in {json_file}: {exc}")


def assert_postgres_init_sql(failures: List[str]) -> None:
    sql_text = (REPO_ROOT / "infra/docker/postgres/init-db.sql").read_text(encoding="utf-8")
    for ext in ("uuid-ossp", "pgcrypto", "vector"):
        if ext not in sql_text:
            failures.append(f"init-db.sql missing required PostgreSQL extension: {ext}")


def assert_env_validator_passes(failures: List[str]) -> None:
    validator_script = REPO_ROOT / "scripts/setup/validate_env.py"
    proc = subprocess.run(
        [sys.executable, str(validator_script), "--allow-example"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        failures.append(
            f"validate_env.py failed on .env.example:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
        )


def assert_prohibited_ai_key_rejected(failures: List[str]) -> None:
    """Verify validate_env.py actively fails if OPENAI_API_KEY is injected."""
    validator_script = REPO_ROOT / "scripts/setup/validate_env.py"
    env_copy = dict(subprocess.os.environ)
    env_copy["OPENAI_API_KEY"] = "sk-prohibited-test-key"
    proc = subprocess.run(
        [sys.executable, str(validator_script), "--allow-example"],
        cwd=str(REPO_ROOT),
        env=env_copy,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode == 0:
        failures.append(
            "Security regression: validate_env.py did NOT fail when OPENAI_API_KEY was present in environment."
        )


def main() -> int:
    print("=" * 72)
    print("LUMO PHASE 0 — AUTOMATED FOUNDATION ACCEPTANCE TEST SUITE")
    print("=" * 72)

    failures: List[str] = []

    tests = [
        ("Verify all 20 Phase 0 files exist and are non-empty", assert_all_files_exist),
        ("Verify brand & ownership identity (LUMO | ProjectX Hub | Prince Verma)", assert_brand_and_ownership),
        ("Verify JSON configuration validity (package.json, tsconfig.base.json)", assert_json_configs_valid),
        ("Verify PostgreSQL pgvector initialization SQL", assert_postgres_init_sql),
        ("Verify .env.example passes validate_env.py", assert_env_validator_passes),
        ("Verify prohibited external AI API key (OPENAI_API_KEY) is actively blocked", assert_prohibited_ai_key_rejected),
    ]

    for description, test_fn in tests:
        before_count = len(failures)
        test_fn(failures)
        if len(failures) == before_count:
            print(f"  [PASS] {description}")
        else:
            print(f"  [FAIL] {description}")

    print("-" * 72)
    if failures:
        print(f"PHASE 0 VERIFICATION FAILED ({len(failures)} error(s)):", file=sys.stderr)
        for item in failures:
            print(f"  - {item}", file=sys.stderr)
        return 1

    print(f"ALL {len(tests)} PHASE 0 ACCEPTANCE CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
