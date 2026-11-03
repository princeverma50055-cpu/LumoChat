from __future__ import annotations

from pathlib import Path
import pkgutil

_REPO_ROOT = next(
    (p for p in Path(__file__).resolve().parents if (p / "backend" / "app").is_dir()),
    Path(__file__).resolve().parents[1],
)
_REL = 'api/dependencies'
_ORDERED = [
    str((_REPO_ROOT / "backend" / "app" / _REL).resolve()) if _REL else str((_REPO_ROOT / "backend" / "app").resolve()),
    str((_REPO_ROOT / "app" / _REL).resolve()) if _REL else str((_REPO_ROOT / "app").resolve()),
    str((_REPO_ROOT / "services" / "api" / "app" / _REL).resolve()) if _REL else str((_REPO_ROOT / "services" / "api" / "app").resolve()),
]
__path__ = [d for d in _ORDERED if Path(d).is_dir()] + [
    p for p in pkgutil.extend_path(__path__, __name__) if str(Path(p).resolve()) not in _ORDERED
]
