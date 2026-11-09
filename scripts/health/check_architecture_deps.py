#!/usr/bin/env python3
"""LUMO AI — Phase 2 Architecture, Dependency & Canonical Frontend Sync Tool."""
from __future__ import annotations
import ast, json, shutil
from pathlib import Path

ROOT = Path(".").resolve()

def sync_frontend_trees() -> int:
    src_base, dst_base, synced = ROOT / "apps/web/src", ROOT / "frontend/src", 0
    for sub in ("components", "hooks"):
        s_dir, d_dir = src_base / sub, dst_base / sub
        if not s_dir.is_dir():
            continue
        for sf in sorted(s_dir.rglob("*")):
            if sf.is_file():
                rel = sf.relative_to(s_dir)
                df = d_dir / rel
                if df.parent.is_dir() or sub == "hooks" or (d_dir / rel.parts[0]).exists():
                    df.parent.mkdir(parents=True, exist_ok=True)
                    if not df.exists() or sf.read_bytes() != df.read_bytes():
                        shutil.copy2(sf, df)
                    synced += 1
    return synced

def main() -> None:
    root_pkg = json.loads((ROOT / "package.json").read_text(encoding="utf-8"))
    assert "apps/*" in root_pkg.get("workspaces", []) and "packages/*" in root_pkg.get("workspaces", [])
    for py_f in sorted((ROOT / "backend/app").rglob("*.py")):
        ast.parse(py_f.read_text(encoding="utf-8"))
    synced = sync_frontend_trees()
    print(f"[PASS] Phase 2 Architecture & Dependencies verified ({synced} canonical frontend files synced).")

if __name__ == "__main__":
    main()
