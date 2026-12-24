"""Complete local repository auditor for LUMO Pro migration.

Scans every text file in the repository (excluding build/dependency caches)
to produce an objective inventory of:
1. Full file counts per top-level directory
2. External AI provider references (OpenAI, Gemini, Groq, Cloudflare, OpenRouter, NVIDIA NIM, Anthropic, Pollinations)
3. References to legacy root `app.` imports vs `backend.app.`
4. Potential hardcoded secret patterns (redacted in output — never prints raw secrets)
5. Multi-model tier references (`lumo-lite`, `lumo-pro-ultra`, `lumo-argon-ultra`)
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

SKIP_DIRS = {
    ".git",
    "node_modules",
    ".next",
    "__pycache__",
    ".pytest_cache",
    ".venv",
    "venv",
    "dist",
    "build",
    "artifacts",
}

TEXT_EXTENSIONS = {
    ".py",
    ".ts",
    ".tsx",
    ".js",
    ".jsx",
    ".mjs",
    ".cjs",
    ".json",
    ".yml",
    ".yaml",
    ".toml",
    ".md",
    ".txt",
    ".sql",
    ".ini",
    ".cfg",
    ".env",
    ".sh",
    ".css",
}

EXTERNAL_PROVIDER_PATTERNS: dict[str, re.Pattern[str]] = {
    "openai": re.compile(r"\b(api\.openai\.com|OPENAI_API_KEY|from openai import|openai/gpt-oss)\b", re.I),
    "gemini": re.compile(r"\b(generativelanguage\.googleapis\.com|GEMINI_API_KEY|google-genai|from google import genai|gemini-[0-9])\b", re.I),
    "anthropic_claude": re.compile(r"\b(api\.anthropic\.com|ANTHROPIC_API_KEY|claude-[0-9])\b", re.I),
    "groq": re.compile(r"\b(api\.groq\.com|GROQ_API_KEY|from groq import)\b", re.I),
    "openrouter": re.compile(r"\b(openrouter\.ai|OPENROUTER_API_KEY)\b", re.I),
    "nvidia_nim": re.compile(r"\b(integrate\.api\.nvidia\.com|NVIDIA_API_KEY|nvidia/nemotron|nvidia_nim)\b", re.I),
    "cloudflare_ai": re.compile(r"\b(api\.cloudflare\.com/client/v4/accounts|CLOUDFLARE_API_TOKEN|CLOUDFLARE_AUTH_TOKEN|@cf/)\b", re.I),
    "pollinations": re.compile(r"\b(pollinations\.ai)\b", re.I),
}

SECRET_PATTERNS: dict[str, re.Pattern[str]] = {
    "groq_key": re.compile(r"gsk_[A-Za-z0-9]{20,}"),
    "openrouter_key": re.compile(r"sk-or-v1-[A-Za-z0-9]{20,}"),
    "openai_key": re.compile(r"sk-(?:proj-)?[A-Za-z0-9_-]{24,}"),
    "google_api_key": re.compile(r"AIza[0-9A-Za-z_-]{30,}"),
    "nvidia_key": re.compile(r"nvapi-[A-Za-z0-9_-]{20,}"),
    "cloudflare_token": re.compile(r"cfut_[A-Za-z0-9_-]{20,}"),
}

LEGACY_MODEL_PATTERN = re.compile(r"\b(lumo-lite|lumo-pro-ultra|lumo-argon-ultra|argon-ultra)\b", re.I)
ROOT_APP_IMPORT_PATTERN = re.compile(r"^\s*(?:from|import)\s+app(?:\.[A-Za-z0-9_]+)*\b", re.M)


def should_scan_file(path: Path) -> bool:
    if path.name.startswith(".env"):
        return True
    if path.name in {"Dockerfile", "Dockerfile.prod", "Makefile", "LICENSE"}:
        return True
    return path.suffix.lower() in TEXT_EXTENSIONS


def audit_repository(repo_root: Path) -> dict[str, Any]:
    dir_counts: Counter[str] = Counter()
    total_files = 0
    scanned_text_files = 0
    provider_hits: dict[str, list[dict[str, Any]]] = defaultdict(list)
    legacy_model_hits: list[dict[str, Any]] = []
    root_app_imports: list[str] = []
    potential_secrets: list[dict[str, Any]] = []
    synthetic_training_hits: list[dict[str, Any]] = []

    synthetic_re = re.compile(r"\b(synthetic_loss|simulated_loss|dummy_weights|fake_train)\b", re.I)

    for path in sorted(repo_root.rglob("*")):
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        if not path.is_file():
            continue

        total_files += 1
        rel = path.relative_to(repo_root)
        top_dir = rel.parts[0] if len(rel.parts) > 1 else "<root>"
        dir_counts[top_dir] += 1

        if not should_scan_file(path):
            continue
        if rel.as_posix() == "scripts/audit_repo.py":
            continue

        try:
            content = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue

        scanned_text_files += 1
        rel_str = rel.as_posix()

        for provider, pattern in EXTERNAL_PROVIDER_PATTERNS.items():
            matches = pattern.findall(content)
            if matches:
                provider_hits[provider].append({"file": rel_str, "match_count": len(matches)})

        legacy_matches = LEGACY_MODEL_PATTERN.findall(content)
        if legacy_matches:
            legacy_model_hits.append({"file": rel_str, "match_count": len(legacy_matches)})

        if path.suffix == ".py" and ROOT_APP_IMPORT_PATTERN.search(content):
            root_app_imports.append(rel_str)

        if synthetic_re.search(content):
            synthetic_training_hits.append({"file": rel_str})

        for secret_kind, pattern in SECRET_PATTERNS.items():
            for match in pattern.finditer(content):
                line_no = content.count("\n", 0, match.start()) + 1
                potential_secrets.append(
                    {
                        "file": rel_str,
                        "line": line_no,
                        "secret_type": secret_kind,
                        "redacted_prefix": match.group(0)[:6] + "***REDACTED***",
                    }
                )

    return {
        "repo_root": str(repo_root.resolve()),
        "total_files": total_files,
        "scanned_text_files": scanned_text_files,
        "files_by_top_level_dir": dict(dir_counts.most_common()),
        "external_provider_references": {k: v for k, v in sorted(provider_hits.items())},
        "legacy_multi_model_references": legacy_model_hits,
        "root_app_python_imports_count": len(root_app_imports),
        "root_app_python_imports_sample": root_app_imports[:40],
        "potential_hardcoded_secrets": potential_secrets,
        "synthetic_training_markers": synthetic_training_hits,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit the LUMO repository before migration.")
    parser.add_argument("--root", type=Path, default=Path("."), help="Repository root path")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON report path")
    args = parser.parse_args()

    report = audit_repository(args.root)
    summary = {
        "total_files": report["total_files"],
        "scanned_text_files": report["scanned_text_files"],
        "top_dirs": report["files_by_top_level_dir"],
        "external_provider_file_counts": {
            k: len(v) for k, v in report["external_provider_references"].items()
        },
        "legacy_multi_model_file_count": len(report["legacy_multi_model_references"]),
        "potential_hardcoded_secrets_count": len(report["potential_hardcoded_secrets"]),
    }

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Audit report saved to {args.output}")

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
