"""Serving: FastAPI app (auth, tenants, SSE), response cache, ingest queue, metrics and alerts.

``create_app`` needs fastapi; the cache, queue and metrics work with the standard library alone.
"""
from .cache import ResponseCache
from .monitor import DEFAULT_ALERT_RULES, AlertRule, Metrics, check_alerts, load_alert_rules
from .worker import IngestQueue


def create_app(*args, **kwargs):  # noqa: ANN002, ANN003 - thin lazy wrapper, see ragkit.serving.api.create_app
    """Build the FastAPI app (imports fastapi lazily)."""
    from .api import create_app as _create_app
    return _create_app(*args, **kwargs)


__all__ = ["create_app", "ResponseCache", "IngestQueue", "Metrics", "AlertRule", "DEFAULT_ALERT_RULES",
           "check_alerts", "load_alert_rules"]
