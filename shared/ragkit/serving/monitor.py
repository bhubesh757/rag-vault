"""Service metrics (counters, gauges, latency summaries with p50/p95/p99), Prometheus text and alert rules.

    m = Metrics()
    m.record_request("/v1/query", 200, latency_ms=42.0, tokens=310, no_answer=False)
    print(m.prometheus_text())
    for alert in check_alerts(m, DEFAULT_ALERT_RULES): print(alert)
"""
from __future__ import annotations

import json
import re
import threading
from collections import deque
from pathlib import Path
from typing import Any, Iterable, Literal

from pydantic import BaseModel

from ..textutil import percentile

_NAME = re.compile(r"[^a-zA-Z0-9_]")


def _metric_name(name: str, prefix: str) -> str:
    n = _NAME.sub("_", name)
    return n if n.startswith(prefix) else f"{prefix}{n}"


def _labels(labels: dict[str, Any]) -> str:
    if not labels:
        return ""
    esc = lambda v: str(v).replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ")  # noqa: E731
    return "{" + ",".join(f'{_NAME.sub("_", k)}="{esc(v)}"' for k, v in sorted(labels.items())) + "}"


class Metrics:
    """Thread-safe in-process metrics. Latency-like series keep the last ``window`` samples for quantiles."""

    def __init__(self, prefix: str = "ragkit_", window: int = 10_000) -> None:
        self.prefix = prefix
        self.window = window
        self._lock = threading.Lock()
        self.counters: dict[tuple[str, tuple[tuple[str, str], ...]], float] = {}
        self.gauges: dict[tuple[str, tuple[tuple[str, str], ...]], float] = {}
        self.samples: dict[str, deque[float]] = {}
        self.sums: dict[str, tuple[float, int]] = {}

    # ------------------------------------------------------------ recording
    def inc(self, name: str, value: float = 1.0, **labels: Any) -> None:
        key = (name, tuple(sorted((k, str(v)) for k, v in labels.items())))
        with self._lock:
            self.counters[key] = self.counters.get(key, 0.0) + value

    def set_gauge(self, name: str, value: float, **labels: Any) -> None:
        key = (name, tuple(sorted((k, str(v)) for k, v in labels.items())))
        with self._lock:
            self.gauges[key] = float(value)

    def observe(self, name: str, value: float) -> None:
        """Add one sample (e.g. ``latency_ms``) to a summary."""
        with self._lock:
            self.samples.setdefault(name, deque(maxlen=self.window)).append(float(value))
            s, n = self.sums.get(name, (0.0, 0))
            self.sums[name] = (s + float(value), n + 1)

    def record_latency(self, value_ms: float) -> None:
        """Shorthand for ``observe("latency_ms", value_ms)``."""
        self.observe("latency_ms", value_ms)

    def record_request(self, path: str, status: int, latency_ms: float, tokens: float = 0.0,
                       no_answer: bool = False, cache_hit: bool | None = None, cost_usd: float = 0.0) -> None:
        """Record one API request (counts, errors, latency, tokens, abstentions, cache hits, cost)."""
        self.inc("requests_total", path=path, status=status)
        if status >= 500:
            self.inc("errors_total", path=path)
        self.observe("latency_ms", latency_ms)
        if tokens:
            self.inc("tokens_total", tokens)
        if cost_usd:
            self.inc("cost_usd_total", cost_usd)
        if no_answer:
            self.inc("no_answer_total")
        if cache_hit is not None:
            self.inc("cache_hits_total" if cache_hit else "cache_misses_total")

    # ------------------------------------------------------------ reading
    def percentiles(self, name: str = "latency_ms") -> dict[str, float]:
        """``{"count", "mean", "p50", "p95", "p99", "max"}`` over the sample window."""
        with self._lock:
            vals = list(self.samples.get(name, ()))
        if not vals:
            return {"count": 0, "mean": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0}
        return {"count": len(vals), "mean": round(sum(vals) / len(vals), 3), "p50": round(percentile(vals, 50), 3),
                "p95": round(percentile(vals, 95), 3), "p99": round(percentile(vals, 99), 3), "max": max(vals)}

    def counter(self, name: str, **labels: Any) -> float:
        """Sum of a counter over all label sets matching ``labels``."""
        want = {k: str(v) for k, v in labels.items()}
        with self._lock:
            return sum(v for (n, lab), v in self.counters.items()
                       if n == name and all(dict(lab).get(k) == x for k, x in want.items()))

    def snapshot(self) -> dict[str, Any]:
        """Derived figures used by alert rules: request/error counts and rates, latency quantiles."""
        req = self.counter("requests_total")
        err = self.counter("errors_total")
        hits, misses = self.counter("cache_hits_total"), self.counter("cache_misses_total")
        lat = self.percentiles("latency_ms")
        return {"requests": req, "errors": err, "error_rate": err / req if req else 0.0,
                "no_answer_rate": self.counter("no_answer_total") / req if req else 0.0,
                "cache_hit_rate": hits / (hits + misses) if hits + misses else 0.0,
                "tokens": self.counter("tokens_total"), "cost_usd": self.counter("cost_usd_total"),
                "p50_ms": lat["p50"], "p95_ms": lat["p95"], "p99_ms": lat["p99"], "mean_ms": lat["mean"]}

    def prometheus_text(self) -> str:
        """Prometheus text exposition (counters, gauges, and summaries with 0.5/0.95/0.99 quantiles)."""
        out: list[str] = []
        with self._lock:
            counters = dict(self.counters)
            gauges = dict(self.gauges)
            samples = {k: list(v) for k, v in self.samples.items()}
            sums = dict(self.sums)
        for kind, data in (("counter", counters), ("gauge", gauges)):
            for name in sorted({n for n, _ in data}):
                mname = _metric_name(name, self.prefix)
                out.append(f"# TYPE {mname} {kind}")
                for (n, lab), v in sorted(data.items()):
                    if n == name:
                        out.append(f"{mname}{_labels(dict(lab))} {v:g}")
        for name, vals in sorted(samples.items()):
            mname = _metric_name(name, self.prefix)
            out.append(f"# TYPE {mname} summary")
            for q in (0.5, 0.95, 0.99):
                out.append(f'{mname}{{quantile="{q}"}} {percentile(vals, q * 100):g}')
            s, n = sums.get(name, (0.0, 0))
            out.append(f"{mname}_sum {s:g}")
            out.append(f"{mname}_count {n}")
        if not out:
            out.append(f"# TYPE {self.prefix}up gauge")
            out.append(f"{self.prefix}up 1")
        return "\n".join(out) + "\n"

    @classmethod
    def from_log(cls, path: str | Path) -> "Metrics":
        """Build metrics from a JSONL request log: {path, status, latency_ms, tokens?, no_answer?, cache_hit?}."""
        m = cls()
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            m.record_request(str(r.get("path", "/v1/query")), int(r.get("status", 200)),
                             float(r.get("latency_ms", 0.0)), float(r.get("tokens", 0) or 0),
                             bool(r.get("no_answer", False)), r.get("cache_hit"), float(r.get("cost_usd", 0) or 0))
        return m


class AlertRule(BaseModel):
    """Fire when ``snapshot()[metric] <op> threshold`` (and at least ``min_requests`` were seen)."""

    name: str
    metric: str
    op: Literal[">", ">=", "<", "<="] = ">"
    threshold: float
    severity: Literal["info", "warning", "critical"] = "warning"
    min_requests: int = 20
    description: str = ""


DEFAULT_ALERT_RULES: list[AlertRule] = [
    AlertRule(name="HighLatencyP95", metric="p95_ms", threshold=3000, description="p95 latency above 3 s"),
    AlertRule(name="HighErrorRate", metric="error_rate", threshold=0.05, severity="critical",
              description="more than 5% of requests fail"),
    AlertRule(name="HighNoAnswerRate", metric="no_answer_rate", threshold=0.3,
              description="over 30% of answers are 'I don't know' (retrieval or coverage regression)"),
]


def load_alert_rules(path: str | Path) -> list[AlertRule]:
    """Read rules from a JSON list (or ``{"rules": [...]}``)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = data.get("rules", []) if isinstance(data, dict) else data
    return [AlertRule.model_validate(r) for r in rows]


def check_alerts(metrics: Metrics | dict[str, Any], rules: Iterable[AlertRule | dict[str, Any]] | None = None
                 ) -> list[dict[str, Any]]:
    """Evaluate rules against a :class:`Metrics` (or a snapshot dict); returns the alerts that fire."""
    snap = metrics.snapshot() if isinstance(metrics, Metrics) else dict(metrics)
    ops = {">": float.__gt__, ">=": float.__ge__, "<": float.__lt__, "<=": float.__le__}
    fired = []
    for r in rules if rules is not None else DEFAULT_ALERT_RULES:
        rule = r if isinstance(r, AlertRule) else AlertRule.model_validate(r)
        value = snap.get(rule.metric)
        if value is None or snap.get("requests", rule.min_requests) < rule.min_requests:
            continue
        if ops[rule.op](float(value), float(rule.threshold)):
            fired.append({"alert": rule.name, "severity": rule.severity, "metric": rule.metric,
                          "value": round(float(value), 4), "op": rule.op, "threshold": rule.threshold,
                          "description": rule.description})
    return fired
