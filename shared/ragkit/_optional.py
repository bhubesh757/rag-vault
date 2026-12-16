"""Lazy import helper for optional backends."""
from __future__ import annotations

import importlib
from types import ModuleType

from .errors import MissingDependency


def require(module: str, pip_name: str | None = None, feature: str = "") -> ModuleType:
    """Import ``module`` or raise :class:`MissingDependency` with the pip line."""
    try:
        return importlib.import_module(module)
    except ImportError as exc:
        raise MissingDependency(module.split(".")[0], pip_name, feature) from exc


def has(module: str) -> bool:
    """True if ``module`` can be imported (does not raise)."""
    try:
        importlib.import_module(module)
        return True
    except Exception:  # noqa: BLE001 - broken installs count as missing
        return False
