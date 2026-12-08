from __future__ import annotations

import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import pkgutil
import sys
from pathlib import Path

_REPO_ROOT = next(
    (p for p in Path(__file__).resolve().parents if (p / "backend" / "app").is_dir()),
    Path(__file__).resolve().parents[1],
)
_ORDERED = [
    str((_REPO_ROOT / "backend" / "app").resolve()),
    str((_REPO_ROOT / "app").resolve()),
    str((_REPO_ROOT / "services" / "api" / "app").resolve()),
]
__path__ = [d for d in _ORDERED if Path(d).is_dir()] + [
    p for p in pkgutil.extend_path(__path__, __name__) if str(Path(p).resolve()) not in _ORDERED
]


class _LumoAppAliasLoader(importlib.abc.Loader):
    def __init__(self, target_name: str) -> None:
        self._target_name = target_name

    def create_module(self, spec):
        return importlib.import_module(self._target_name)

    def exec_module(self, module) -> None:
        pass


class _LumoAppAliasFinder(importlib.abc.MetaPathFinder):
    """Ensures `backend.app.*` and `app.*` share identical module singletons."""

    def find_spec(self, fullname: str, path=None, target=None):
        if fullname == "backend.app":
            return None
        if fullname.startswith("backend.app."):
            canonical = fullname[len("backend."):]
            if canonical in sys.modules:
                return importlib.machinery.ModuleSpec(fullname, _LumoAppAliasLoader(canonical))
            try:
                spec = importlib.util.find_spec(canonical)
            except Exception:
                spec = None
            if spec is not None:
                return importlib.machinery.ModuleSpec(fullname, _LumoAppAliasLoader(canonical))
        return None


if not any(isinstance(f, _LumoAppAliasFinder) for f in sys.meta_path):
    sys.meta_path.insert(0, _LumoAppAliasFinder())

if __name__ == "backend.app" and "app" in sys.modules:
    sys.modules["backend.app"] = sys.modules["app"]
elif __name__ == "app" and "backend.app" in sys.modules:
    sys.modules["backend.app"] = sys.modules["app"]
