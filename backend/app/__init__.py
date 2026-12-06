from __future__ import annotations

import importlib
import importlib.abc
import importlib.machinery
from pathlib import Path
import sys

_APP_DIR = Path(__file__).resolve().parent
_BACKEND_DIR = _APP_DIR.parent
_REPO_ROOT = _BACKEND_DIR.parent

for _p in (str(_REPO_ROOT), str(_BACKEND_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


class _DualImportAliasFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """
    Eliminates duplicate singletons when modules mix `from app.*` and `from backend.app.*`.
    Redirects `alias_prefix.*` imports to the exact same module object in `sys.modules`.
    """

    def __init__(self, alias_prefix: str, target_prefix: str) -> None:
        self.alias_prefix = alias_prefix
        self.target_prefix = target_prefix
        self._in_progress: set[str] = set()

    def _resolve_target(self, fullname: str) -> str | None:
        if fullname == self.alias_prefix:
            return self.target_prefix
        if fullname.startswith(self.alias_prefix + "."):
            return self.target_prefix + fullname[len(self.alias_prefix) :]
        return None

    def find_spec(self, fullname: str, path=None, target=None):
        target_name = self._resolve_target(fullname)
        if not target_name:
            return None
        if fullname in self._in_progress or target_name in self._in_progress:
            return None

        self._in_progress.add(fullname)
        try:
            mod = sys.modules.get(target_name)
            if mod is None:
                mod = importlib.import_module(target_name)
            is_pkg = hasattr(mod, "__path__")
            spec = importlib.machinery.ModuleSpec(fullname, self, is_package=is_pkg)
            if is_pkg:
                spec.submodule_search_locations = list(mod.__path__)
            return spec
        finally:
            self._in_progress.discard(fullname)

    def create_module(self, spec):
        target_name = self._resolve_target(spec.name)
        if not target_name:
            return None
        mod = sys.modules[target_name]
        sys.modules[spec.name] = mod
        return mod

    def exec_module(self, module) -> None:
        return None


def _install_alias_bridge() -> None:
    if __name__ == "backend.app":
        alias_prefix, target_prefix = "app", "backend.app"
    elif __name__ == "app":
        alias_prefix, target_prefix = "backend.app", "app"
    else:
        return

    already_installed = any(
        isinstance(f, _DualImportAliasFinder) and f.alias_prefix == alias_prefix
        for f in sys.meta_path
    )
    if not already_installed:
        sys.meta_path.insert(0, _DualImportAliasFinder(alias_prefix, target_prefix))

    sys.modules.setdefault(alias_prefix, sys.modules[__name__])


_install_alias_bridge()
