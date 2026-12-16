"""Logging helpers: stdlib logging, level from ``RAGKIT_LOG_LEVEL`` (default WARNING)."""
from __future__ import annotations

import logging
import os

_CONFIGURED = False


def get_logger(name: str) -> logging.Logger:
    """Return a logger under the ``ragkit`` namespace, configuring the root once."""
    global _CONFIGURED
    if not _CONFIGURED:
        root = logging.getLogger("ragkit")
        if not root.handlers:
            handler = logging.StreamHandler()
            handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
            root.addHandler(handler)
        level = os.environ.get("RAGKIT_LOG_LEVEL", "WARNING").upper()
        root.setLevel(getattr(logging, level, logging.WARNING))
        root.propagate = False
        _CONFIGURED = True
    if not name.startswith("ragkit"):
        name = f"ragkit.{name}"
    return logging.getLogger(name)
