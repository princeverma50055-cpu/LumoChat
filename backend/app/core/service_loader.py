"""
LUMO Non-Destructive Service Loader (Stage 2)
Bridges hyphenated service directories under `services/` into importable Python modules
and provides a singleton registry for all 117 advanced AI modules + `services/api`.
"""
from __future__ import annotations

import importlib.util
import logging
import sys
import types
from pathlib import Path
from types import ModuleType
from typing import Any, Dict

logger = logging.getLogger("lumo.service_loader")

REPO_ROOT = Path(__file__).resolve().parents[3]
SERVICES_ROOT = REPO_ROOT / "services"

SERVICE_DOMAIN_MAP: Dict[str, str] = {
    "brain": "ai-core/brain",
    "memory": "ai-core/memory",
    "knowledge_engine": "knowledge-engine",
    "agent_intelligence": "agent-intelligence",
    "ai_security": "ai-security",
    "multimodal": "multimodal",
    "optimization": "ai-research/optimization",
    "training": "ai-research/training",
    "ai_evaluation": "ai-evaluation",
    "ai_observability": "ai-observability",
    "personalization": "personalization",
}

_MODULE_CACHE: Dict[str, ModuleType] = {}


def _ensure_package_hierarchy(domain: str, domain_dir: Path) -> str:
    """Ensures `lumo_services` and `lumo_services.<domain>` exist as packages in `sys.modules`."""
    root_pkg_name = "lumo_services"
    if root_pkg_name not in sys.modules:
        root_pkg = types.ModuleType(root_pkg_name)
        root_pkg.__path__ = [str(SERVICES_ROOT)]  # type: ignore[attr-defined]
        root_pkg.__package__ = root_pkg_name
        sys.modules[root_pkg_name] = root_pkg

    domain_pkg_name = f"{root_pkg_name}.{domain}"
    if domain_pkg_name not in sys.modules:
        domain_pkg = types.ModuleType(domain_pkg_name)
        domain_pkg.__path__ = [str(domain_dir)]  # type: ignore[attr-defined]
        domain_pkg.__package__ = domain_pkg_name
        sys.modules[domain_pkg_name] = domain_pkg
        setattr(sys.modules[root_pkg_name], domain, domain_pkg)

    return domain_pkg_name


def load_domain_module(domain: str, module_name: str) -> ModuleType:
    cache_key = f"lumo_services.{domain}.{module_name}"
    if cache_key in _MODULE_CACHE:
        return _MODULE_CACHE[cache_key]
    if cache_key in sys.modules:
        _MODULE_CACHE[cache_key] = sys.modules[cache_key]
        return sys.modules[cache_key]

    if domain not in SERVICE_DOMAIN_MAP:
        raise ValueError(
            f"Unknown LUMO service domain '{domain}'. Valid domains: {list(SERVICE_DOMAIN_MAP.keys())}"
        )

    rel_dir = SERVICE_DOMAIN_MAP[domain]
    domain_dir = SERVICES_ROOT / rel_dir
    file_path = domain_dir / f"{module_name}.py"
    if not file_path.is_file():
        raise FileNotFoundError(f"Module file not found: {file_path}")

    domain_pkg_name = _ensure_package_hierarchy(domain, domain_dir)

    dir_str = str(domain_dir)
    if dir_str not in sys.path:
        sys.path.insert(0, dir_str)

    spec = importlib.util.spec_from_file_location(cache_key, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to create module spec for {file_path}")

    mod = importlib.util.module_from_spec(spec)
    mod.__package__ = domain_pkg_name
    sys.modules[cache_key] = mod
    setattr(sys.modules[domain_pkg_name], module_name, mod)
    spec.loader.exec_module(mod)
    _MODULE_CACHE[cache_key] = mod
    return mod


def load_all_domain_modules(domain: str) -> Dict[str, ModuleType]:
    if domain not in SERVICE_DOMAIN_MAP:
        raise ValueError(f"Unknown domain: {domain}")
    domain_dir = SERVICES_ROOT / SERVICE_DOMAIN_MAP[domain]
    loaded: Dict[str, ModuleType] = {}
    if not domain_dir.is_dir():
        return loaded
    for py_file in sorted(domain_dir.glob("*.py")):
        if py_file.name.startswith("__"):
            continue
        mod_name = py_file.stem
        loaded[mod_name] = load_domain_module(domain, mod_name)
    return loaded


def instantiate_first_class(module: ModuleType, *init_args: Any, **init_kwargs: Any) -> Any:
    for attr_name in dir(module):
        if attr_name.startswith("_"):
            continue
        attr = getattr(module, attr_name)
        if isinstance(attr, type) and getattr(attr, "__module__", None) == module.__name__:
            try:
                return attr(*init_args, **init_kwargs)
            except TypeError:
                continue
    for attr_name in dir(module):
        if attr_name.startswith("lumo_"):
            return getattr(module, attr_name)
    raise AttributeError(f"No primary instantiable class found in module {module.__name__}")


class LumoServiceRegistry:
    def __init__(self) -> None:
        self._domains: Dict[str, Dict[str, ModuleType]] = {}
        self._instances: Dict[str, Any] = {}
        self._initialized = False

    def initialize_all(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for domain in SERVICE_DOMAIN_MAP:
            mods = load_all_domain_modules(domain)
            self._domains[domain] = mods
            counts[domain] = len(mods)
        self._initialized = True
        return counts

    def get_module(self, domain: str, module_name: str) -> ModuleType:
        if domain in self._domains and module_name in self._domains[domain]:
            return self._domains[domain][module_name]
        return load_domain_module(domain, module_name)

    def get_instance(self, domain: str, module_name: str, *args: Any, **kwargs: Any) -> Any:
        key = f"{domain}.{module_name}"
        if key not in self._instances:
            mod = self.get_module(domain, module_name)
            self._instances[key] = instantiate_first_class(mod, *args, **kwargs)
        return self._instances[key]

    def summary(self) -> Dict[str, Any]:
        if not self._initialized:
            self.initialize_all()
        domain_counts = {d: len(m) for d, m in self._domains.items()}
        return {
            "initialized": self._initialized,
            "total_domains": len(domain_counts),
            "total_modules_loaded": sum(domain_counts.values()),
            "domains": domain_counts,
        }


service_registry = LumoServiceRegistry()
