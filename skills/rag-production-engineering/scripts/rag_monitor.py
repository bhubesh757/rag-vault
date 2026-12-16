#!/usr/bin/env python3
"""Summarise RAG service traffic (p50/p95/p99 latency, error, abstention and cache rates, tokens, cost) and evaluate alert rules.

Examples:
    python3 rag_monitor.py demo                                   # simulated healthy window, then an incident
    python3 rag_monitor.py --log ../data/requests.jsonl --alerts ../data/alerts.json
    python3 rag_monitor.py --log ../data/requests_healthy.jsonl --alerts ../data/alerts.json --json
    python3 rag_monitor.py --log requests.jsonl --prometheus > metrics.prom
    python3 rag_monitor.py --log requests.jsonl --fail-on critical  # only critical alerts fail the run

Log format, one JSON object per line (what an API middleware writes):
    {"path": "/v1/query", "status": 200, "latency_ms": 840.2, "tokens": 1100,
     "cost_usd": 0.0027, "no_answer": false, "cache_hit": true}

Alert rules: JSON list (or {"rules": [...]}) of
    {"name", "metric", "op": ">"|">="|"<"|"<=", "threshold", "severity", "min_requests", "description"}
on metrics: requests, errors, error_rate, no_answer_rate, cache_hit_rate, tokens,
cost_usd, p50_ms, p95_ms, p99_ms, mean_ms. Without --alerts the built-in defaults apply.

Exit codes: 0 no alert at or above --fail-on, 1 alerts fired, 2 bad input. `demo` always exits 0.
"""
import _bootstrap  # noqa: F401

import argparse
import json
import random
import sys
from pathlib import Path

import _cli
from ragkit.serving.monitor import DEFAULT_ALERT_RULES, Metrics, check_alerts, load_alert_rules
from ragkit.textutil import percentile

SEVERITY = {"info": 0, "warning": 1, "critical": 2}


def per_path(rows: list[dict]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for r in rows:
        out.setdefault(str(r.get("path", "/v1/query")), []).append(r)
    table = {}
    for p, rs in sorted(out.items()):
        lat = [float(r.get("latency_ms", 0)) for r in rs]
        table[p] = {"requests": len(rs), "errors": sum(int(r.get("status", 200)) >= 500 for r in rs),
                    "p50_ms": round(percentile(lat, 50), 1), "p95_ms": round(percentile(lat, 95), 1)}
    return table


def report(title: str, m: Metrics, rules, paths: dict | None = None, quiet: bool = False) -> dict:
    snap = m.snapshot()
    alerts = check_alerts(m, rules)
    if quiet:
        return {"title": title, "snapshot": snap, "alerts": alerts, "paths": paths or {}}
    print(f"== {title}")
    print(f"requests {snap['requests']:.0f}   errors {snap['errors']:.0f} ({snap['error_rate']:.1%})   "
          f"no-answer {snap['no_answer_rate']:.1%}   cache hit {snap['cache_hit_rate']:.1%}")
    print(f"latency  p50 {snap['p50_ms']:.0f} ms   p95 {snap['p95_ms']:.0f} ms   p99 {snap['p99_ms']:.0f} ms   "
          f"mean {snap['mean_ms']:.0f} ms")
    print(f"tokens   {snap['tokens']:.0f}   cost ${snap['cost_usd']:.4f}")
    if paths:
        print(f"\n{'path':<20} {'requests':>8} {'errors':>6} {'p50 ms':>8} {'p95 ms':>8}")
        for p, row in paths.items():
            print(f"{p:<20} {row['requests']:>8} {row['errors']:>6} {row['p50_ms']:>8.0f} {row['p95_ms']:>8.0f}")
    if alerts:
        print(f"\nALERTS ({len(alerts)})")
        for a in alerts:
            print(f"  [{a['severity'].upper():<8}] {a['alert']}: {a['metric']} = {a['value']:g} "
                  f"{a['op']} {a['threshold']:g}  {a['description']}")
    else:
        print("\nno alerts")
    print()
    return {"title": title, "snapshot": snap, "alerts": alerts, "paths": paths or {}}


def simulate(m: Metrics, n: int, rng: random.Random, base_ms: float, slow: float, err: float, idk: float,
             hit: float) -> None:
    for _ in range(n):
        lat = rng.lognormvariate(0, 0.3) * base_ms * (5 if rng.random() < slow else 1)
        status = 503 if rng.random() < err else 200
        tokens = max(0, int(rng.gauss(900, 150)))
        m.record_request("/v1/query", status, lat, tokens=tokens, no_answer=status == 200 and rng.random() < idk,
                         cache_hit=rng.random() < hit, cost_usd=tokens * 0.0000025)


def cmd_demo(a: argparse.Namespace, rules) -> int:
    rng = random.Random(42)
    healthy, incident = Metrics(), Metrics()
    simulate(healthy, 200, rng, 700, 0.0, 0.0, 0.06, 0.35)
    simulate(incident, 200, rng, 1100, 0.15, 0.08, 0.35, 0.05)
    out = [report("healthy window (simulated)", healthy, rules, quiet=a.json),
           report("incident window (simulated)", incident, rules, quiet=a.json)]
    if a.json:
        _cli.dump({"windows": out})
        return 0
    if a.prometheus:
        print(incident.prometheus_text())
    print("demo: the incident window fires alerts; with --log, fired alerts make the exit code 1.")
    return 0


def cmd_log(a: argparse.Namespace, rules) -> int:
    path = Path(a.log)
    if not path.is_file():
        raise FileNotFoundError(f"--log {a.log} not found")
    rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not rows:
        raise ValueError(f"{a.log} has no requests")
    m = Metrics.from_log(path)
    if a.json:
        snap = m.snapshot()
        alerts = check_alerts(m, rules)
        _cli.dump({"log": str(path), "snapshot": snap, "alerts": alerts, "paths": per_path(rows)})
    else:
        alerts = report(f"{path.name} ({len(rows)} requests)", m, rules, per_path(rows))["alerts"]
    if a.prometheus:
        print(m.prometheus_text())
    failing = [x for x in alerts if SEVERITY[x["severity"]] >= SEVERITY[a.fail_on]]
    return 1 if failing else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", nargs="?", choices=["demo"], help="simulate traffic instead of reading --log")
    ap.add_argument("--log", help="JSONL request log")
    ap.add_argument("--alerts", help="alert rules JSON (default: built-in rules)")
    ap.add_argument("--fail-on", choices=list(SEVERITY), default="info",
                    help="lowest alert severity that makes the exit code 1 (default: any alert)")
    ap.add_argument("--prometheus", action="store_true", help="also print Prometheus text exposition")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--mock", action="store_true", help="accepted for CLI consistency; nothing here calls a model")
    a = ap.parse_args()
    rules = load_alert_rules(a.alerts) if a.alerts else DEFAULT_ALERT_RULES
    if a.mode == "demo":
        return cmd_demo(a, rules)
    if not a.log:
        ap.error("give --log FILE or the 'demo' command")
    return cmd_log(a, rules)


if __name__ == "__main__":
    sys.exit(_cli.run(main))
