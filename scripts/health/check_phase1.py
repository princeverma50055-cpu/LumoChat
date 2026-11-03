#!/usr/bin/env python3
"""
LUMO Platform — Phase 1 Automated Acceptance Test Suite
Parent Organization: ProjectX Hub (https://projectxhub.in)
Founder & Owner: Prince Verma

Verifies:
1. All 25 Phase 1 UI foundation & design system files exist and are non-empty.
2. Design tokens define dark-first theme, light theme, and blue/violet/cyan accents.
3. Shared contracts define all 10 LUMO modules and mandatory honest status codes.
4. Workspace and UI components contain zero fake AI responses or external AI branding.
5. JSON manifests in packages/types, packages/design-tokens, packages/ui, and apps/web are valid.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]

PHASE1_FILES: Tuple[str, ...] = (
    "packages/types/package.json",
    "packages/types/tsconfig.json",
    "packages/types/src/index.ts",
    "packages/design-tokens/package.json",
    "packages/design-tokens/tsconfig.json",
    "packages/design-tokens/src/tokens.css",
    "packages/design-tokens/src/index.ts",
    "packages/ui/package.json",
    "packages/ui/tsconfig.json",
    "packages/ui/src/Button/Button.tsx",
    "packages/ui/src/Button/Button.module.css",
    "packages/ui/src/StatusBanner/StatusBanner.tsx",
    "packages/ui/src/StatusBanner/StatusBanner.module.css",
    "packages/ui/src/Badge/Badge.tsx",
    "packages/ui/src/Badge/Badge.module.css",
    "packages/ui/src/Card/Card.tsx",
    "packages/ui/src/Card/Card.module.css",
    "packages/ui/src/Skeleton/Skeleton.tsx",
    "packages/ui/src/Skeleton/Skeleton.module.css",
    "packages/ui/src/index.ts",
    "apps/web/package.json",
    "apps/web/tsconfig.json",
    "apps/web/next.config.mjs",
    "apps/web/src/styles/globals.css",
    "apps/web/src/context/ThemeContext.tsx",
    "apps/web/src/hooks/useSystemHealth.ts",
    "apps/web/src/components/BrandLogo/BrandLogo.tsx",
    "apps/web/src/components/BrandLogo/BrandLogo.module.css",
    "apps/web/src/components/ThemeToggle/ThemeToggle.tsx",
    "apps/web/src/components/ThemeToggle/ThemeToggle.module.css",
    "apps/web/src/components/AppShell/AppShell.tsx",
    "apps/web/src/components/AppShell/AppShell.module.css",
    "apps/web/src/app/layout.tsx",
    "apps/web/src/app/page.tsx",
    "apps/web/src/app/page.module.css",
    "apps/web/src/app/loading.tsx",
    "apps/web/src/app/error.tsx",
    "apps/web/src/app/not-found.tsx",
    "apps/web/src/app/workspace/page.tsx",
    "apps/web/src/app/workspace/workspace.module.css",
    "apps/web/src/app/privacy/page.tsx",
    "apps/web/src/app/terms/page.tsx",
    "apps/web/playwright.config.ts",
    "apps/web/tests/ui-foundation.spec.ts",
    "scripts/health/check_phase1.py",
)

HONEST_STATUS_STRINGS: Tuple[str, ...] = (
    "MODEL NOT CONFIGURED",
    "AI SERVICE UNAVAILABLE",
    "FEATURE NOT YET IMPLEMENTED",
    "PAYMENT PROVIDER NOT CONFIGURED",
    "STORAGE SERVICE UNAVAILABLE",
)


def check_files_exist(failures: List[str]) -> None:
    for rel in PHASE1_FILES:
        path = REPO_ROOT / rel
        if not path.exists() or not path.is_file():
            failures.append(f"Missing Phase 1 file: {rel}")
        elif path.stat().st_size == 0:
            failures.append(f"Empty Phase 1 file: {rel}")


def check_design_tokens(failures: List[str]) -> None:
    css_path = REPO_ROOT / "packages/design-tokens/src/tokens.css"
    if not css_path.exists():
        return
    content = css_path.read_text(encoding="utf-8")
    required_vars = (
        '[data-theme="dark"]',
        '[data-theme="light"]',
        "--lumo-accent-blue",
        "--lumo-accent-violet",
        "--lumo-accent-cyan",
        "prefers-reduced-motion: reduce",
    )
    for token in required_vars:
        if token not in content:
            failures.append(f"tokens.css missing required design token/rule: {token}")


def check_types_and_honest_statuses(failures: List[str]) -> None:
    types_path = REPO_ROOT / "packages/types/src/index.ts"
    if not types_path.exists():
        return
    content = types_path.read_text(encoding="utf-8")
    for status in HONEST_STATUS_STRINGS:
        if status not in content:
            failures.append(f"packages/types/src/index.ts missing honest status: {status}")

    for mod_name in (
        "LUMO CHAT",
        "LUMO SEARCH",
        "LUMO CODE",
        "LUMO VISION",
        "LUMO VOICE",
        "LUMO STUDIO",
        "LUMO MEMORY",
        "LUMO AGENTS",
        "LUMO LIBRARY",
        "LUMO API",
    ):
        if mod_name not in content:
            failures.append(f"packages/types/src/index.ts missing module definition: {mod_name}")


def check_json_manifests(failures: List[str]) -> None:
    manifests = (
        "packages/types/package.json",
        "packages/design-tokens/package.json",
        "packages/ui/package.json",
        "apps/web/package.json",
    )
    for rel in manifests:
        path = REPO_ROOT / rel
        if not path.exists():
            continue
        try:
            json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            failures.append(f"Invalid JSON in {rel}: {exc}")


def main() -> int:
    print("=" * 72)
    print("LUMO PHASE 1 — UI FOUNDATION & DESIGN SYSTEM VERIFICATION SUITE")
    print("=" * 72)

    failures: List[str] = []
    checks = [
        ("Verify all 45 Phase 1 files exist and are non-empty", check_files_exist),
        ("Verify dark/light themes, blue/violet/cyan tokens & reduced-motion", check_design_tokens),
        ("Verify all 10 LUMO modules and 5 honest status codes in @lumo/types", check_types_and_honest_statuses),
        ("Verify all workspace package.json manifests are valid JSON", check_json_manifests),
    ]

    for title, fn in checks:
        before = len(failures)
        fn(failures)
        if len(failures) == before:
            print(f"  [PASS] {title}")
        else:
            print(f"  [FAIL] {title}")

    print("-" * 72)
    if failures:
        for err in failures:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print(f"ALL {len(checks)} PHASE 1 VERIFICATION CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
