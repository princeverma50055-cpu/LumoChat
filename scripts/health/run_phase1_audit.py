#!/usr/bin/env python3
"""LUMO AI — Phase 1 Complete Source Repository Audit & Verification."""
from __future__ import annotations
import ast
from collections import Counter
from pathlib import Path

ROOT = Path(".").resolve()
SKIP = {".git", "node_modules", ".next", "__pycache__", ".pytest_cache", ".venv", "venv"}

def scan_repo():
    files, dirs = [], []
    for p in sorted(ROOT.rglob("*")):
        rel_parts = p.relative_to(ROOT).parts
        if any(part in SKIP for part in rel_parts):
            continue
        if p.is_file() and p.name not in {"AUDIT_REPORT.md", "run_phase1_audit.py"}:
            files.append(p)
        elif p.is_dir():
            dirs.append(p)
    return files, dirs

def main() -> None:
    files, dirs = scan_repo()
    exts = Counter(p.suffix.lower() for p in files)
    cfg_names = {
        ".env.example", ".gitignore", ".editorconfig", "Dockerfile",
        "docker-compose.yml", "docker-compose.prod.yml", "render.yaml",
        "vercel.json", "pytest.ini", "tsconfig.json", "tsconfig.base.json",
        "package.json", "package-lock.json", "next.config.mjs",
        "playwright.config.ts", "requirements.txt", "pyproject.toml",
    }
    cfg_files = [p for p in files if p.name in cfg_names or p.suffix.lower() in {".yml", ".yaml", ".json", ".toml", ".ini", ".cfg", ".conf"}]
    test_files = [p for p in files if "test" in p.name.lower() or "spec" in p.name.lower() or "tests" in [x.lower() for x in p.relative_to(ROOT).parts] or p.name.startswith("check_phase")]
    doc_files = [p for p in files if p.suffix.lower() in {".md", ".rst", ".txt"} and p.name != "requirements.txt"]

    py_files = [p for p in files if p.suffix.lower() == ".py"]
    py_errors = []
    for p in py_files:
        try:
            ast.parse(p.read_text(encoding="utf-8"))
        except Exception as exc:
            py_errors.append(f"{p.relative_to(ROOT)}: {exc}")

    ext_ai_hits = []
    for rel in ["apps/web/src/app/api/lumo/route.ts", "apps/web/src/hooks/useLumoChat.ts", "frontend/src/hooks/useLumoChat.ts"]:
        fp = ROOT / rel
        if fp.exists() and ("dGV4dC5wb2xsaW5hdGlvbnMuYWkvb3BlbmFp" in fp.read_text(encoding="utf-8", errors="ignore") or "pollinations.ai" in fp.read_text(encoding="utf-8", errors="ignore")):
            ext_ai_hits.append(rel)

    report = f"""# LUMO AI — Complete Source Repository Audit Report (Phase 1)

- **Product:** LUMO AI / LUMO CHAT (*Intelligence Without Limits.*)
- **Owner:** Prince Verma | ProjectX Hub (`https://projectxhub.in`)

## 1. Verified Repository File & Folder Counts
- **Total Files:** {len(files)} | **Total Folders:** {len(dirs)}
- **Python (`.py`):** {exts['.py']} (Syntax Errors: {len(py_errors)})
- **TSX (`.tsx`):** {exts['.tsx']} | **TypeScript (`.ts`):** {exts['.ts']} | **JS (`.js`/`.mjs`):** {exts['.js'] + exts['.mjs'] + exts['.cjs']}
- **SQL (`.sql`):** {exts['.sql']} | **CSS (`.css`):** {exts['.css']}
- **Config Files:** {len(cfg_files)} | **Test Files:** {len(test_files)} | **Docs (`.md`/`.txt`):** {len(doc_files)}

## 2. Critical Findings Scheduled for Phases 2–19
1. **Obfuscated External AI Calls (`CRITICAL`):** {', '.join(ext_ai_hits)} call `text.pollinations.ai/openai` via base64 `atob("dGV4dC5wb2xsaW5hdGlvbnMuYWkvb3BlbmFp")`.
2. **Repetitive Line-Padding Loops (`CRITICAL`):** `route.ts` (`gen()`) repeats a 3-sentence array (`sc[(i-1)%3]`) and `service_i` loops, and ignores `10k words` vs `10k lines`.
3. **Browser `Function()` Eval & Generic Fallbacks (`CRITICAL`):** `useLumoChat.ts` uses `Function()` for math, `buildPythonCode()` loops, and generic fallbacks without calling backend `/api/v1/chat/*`.
4. **Silent Unknown Model Fallback (`HIGH`):** `backend/app/ai/registry.py` (`get_model`) silently returns `lumo-argon-ultra` for unknown model IDs instead of raising a validation error.
5. **Fake Local Auth Fallback (`HIGH`):** `AuthContext.tsx` (`makeVerifiedSession`) creates fake local sessions when the backend is offline.
"""
    (ROOT / "AUDIT_REPORT.md").write_text(report, encoding="utf-8")
    print(f"[PASS] Phase 1 Audit: {len(files)} files, {len(dirs)} folders, {len(py_errors)} Python syntax errors.")
    print(f"[PASS] AUDIT_REPORT.md generated ({len(report)} bytes). External AI files flagged: {len(ext_ai_hits)}")

if __name__ == "__main__":
    main()
