"""Evaluation runner, report comparison, regression gates and optional RAGAS / DeepEval adapters.

Dataset rows (JSONL or dicts): ``question``, ``ground_truth``, and gold evidence as
``gold_chunk_sources`` (file names) and/or ``gold_chunk_ids``. Optional per-row
``filter``, ``tenant``, ``user_groups``, ``namespace``.

    rep = run_eval(RAGPipeline.mock(), load_dataset("eval.jsonl"))
    gate = check_thresholds(rep, {"recall@5": 0.8, "faithfulness": 0.9, "p95_ms": {"max": 2000}})
    sys.exit(0 if gate.passed else 1)
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

from .._optional import require
from ..errors import ConfigError
from ..llm.base import IDK
from ..models import EvalCaseResult, EvalReport, ThresholdResult
from ..textutil import percentile
from . import answer_metrics as A
from .retrieval_metrics import retrieval_scores

LOWER_IS_BETTER = ("_ms", "latency", "cost", "tokens", "hallucination_rate", "idk_rate", "error_rate")


def load_dataset(path: str | Path) -> list[dict[str, Any]]:
    """Read a JSONL (or JSON list) evaluation dataset; every row needs ``question``."""
    p = Path(path)
    if not p.is_file():
        raise ConfigError(f"dataset not found: {p}")
    raw = p.read_text(encoding="utf-8")
    try:
        rows = json.loads(raw) if p.suffix.lower() == ".json" else \
            [json.loads(line) for line in raw.splitlines() if line.strip()]
    except ValueError as exc:
        raise ConfigError(f"{p}: invalid JSON: {exc}") from exc
    for i, r in enumerate(rows, 1):
        if not isinstance(r, dict) or not r.get("question"):
            raise ConfigError(f"{p}: row {i} has no 'question'")
    return rows


def _base(src: str) -> str:
    return str(src).replace("\\", "/").split("/")[-1]


def _eval_case(pipeline: Any, row: dict[str, Any], k: int, judge: Any) -> EvalCaseResult:
    q = row["question"]
    gt = str(row.get("ground_truth") or "")
    kw = {key: row[key] for key in ("filter", "tenant", "user_groups", "namespace") if key in row}
    t0 = time.perf_counter()
    try:
        ans = pipeline.query(q, k=k, **kw)
    except TypeError:  # pipelines without a k parameter
        ans = pipeline.query(q, **kw)
    latency = (time.perf_counter() - t0) * 1000
    hits = list(ans.hits)
    contexts = [h.chunk.text for h in hits]
    gold_ids = list(row.get("gold_chunk_ids") or [])
    gold_src = {_base(s) for s in row.get("gold_chunk_sources") or []}
    if gold_ids:
        retrieved, relevant = [h.chunk.id for h in hits], gold_ids
    else:
        retrieved = [_base(h.chunk.metadata.get("source") or h.chunk.doc_id) for h in hits]
        relevant = sorted(gold_src)
    m = retrieval_scores(retrieved, relevant, k) if relevant else {}
    if relevant and not gold_ids:  # chunk-level precision: share of returned chunks that come from a gold source
        top = retrieved[:k]
        m[f"precision@{k}"] = sum(1 for s in top if s in gold_src) / len(top) if top else 0.0
    gold_chunks = set(gold_ids) | {h.chunk.id for h in hits
                                   if _base(h.chunk.metadata.get("source") or h.chunk.doc_id) in gold_src}
    halluc = A.detect_hallucinations(ans.answer, contexts, judge=judge)
    m.update({
        "faithfulness": A.faithfulness(ans.answer, contexts, judge=judge),
        "answer_relevancy": A.answer_relevancy(q, ans.answer),
        "context_precision": A.context_precision(q, contexts, gt or None),
        "context_recall": A.context_recall(gt, contexts) if gt else 0.0,
        "citation_correctness": A.citation_correctness(ans.answer, {h.chunk.id for h in hits},
                                                       gold_chunks or None)["score"],
        "answer_correctness": A.answer_correctness(ans.answer, gt) if gt else 0.0,
        "hallucination_rate": 1.0 if halluc else 0.0,
        "idk_rate": 1.0 if IDK in ans.answer else 0.0,
    })
    usage = ans.usage or {}
    return EvalCaseResult(question=q, answer=ans.answer, ground_truth=gt, retrieved=retrieved, relevant=relevant,
                          metrics={key: round(v, 6) for key, v in m.items()}, hallucinations=halluc,
                          latency_ms=round(latency, 3), input_tokens=int(usage.get("input_tokens", 0)),
                          output_tokens=int(usage.get("output_tokens", 0)), cost_usd=float(usage.get("cost_usd", 0)))


def run_eval(pipeline: Any, dataset: Iterable[dict[str, Any]] | str | Path, k: int = 5, name: str = "run",
             judge: Any = None, config: dict[str, Any] | None = None) -> EvalReport:
    """Run every question through ``pipeline.query`` and aggregate retrieval, answer, latency and cost metrics."""
    rows = load_dataset(dataset) if isinstance(dataset, (str, Path)) else list(dataset)
    cases: list[EvalCaseResult] = []
    for row in rows:
        try:
            cases.append(_eval_case(pipeline, row, k, judge))
        except Exception as exc:  # noqa: BLE001 - one failing question must not hide the others
            cases.append(EvalCaseResult(question=str(row.get("question")), error=f"{type(exc).__name__}: {exc}"))
    ok = [c for c in cases if c.error is None]
    keys = sorted({key for c in ok for key in c.metrics})
    metrics = {key: round(sum(c.metrics.get(key, 0.0) for c in ok) / len(ok), 6) for key in keys} if ok else {}
    metrics["error_rate"] = round((len(cases) - len(ok)) / len(cases), 6) if cases else 0.0
    lat = [c.latency_ms for c in ok]
    latency = {"p50_ms": round(percentile(lat, 50), 3), "p95_ms": round(percentile(lat, 95), 3),
               "p99_ms": round(percentile(lat, 99), 3), "mean_ms": round(sum(lat) / len(lat), 3)} if lat else \
        {"p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0, "mean_ms": 0.0}
    n = len(ok) or 1
    tin, tout = sum(c.input_tokens for c in ok), sum(c.output_tokens for c in ok)
    total_cost = sum(c.cost_usd for c in ok)
    cost = {"input_tokens": float(tin), "output_tokens": float(tout), "tokens_per_query": round((tin + tout) / n, 2),
            "cost_usd": round(total_cost, 8), "cost_per_query_usd": round(total_cost / n, 8)}
    cfg = config or {}
    if not cfg and hasattr(pipeline, "config"):
        try:
            cfg = pipeline.config.model_dump()
        except Exception:  # noqa: BLE001
            cfg = {}
    return EvalReport(name=name, n=len(cases), k=k, metrics=metrics, latency=latency, cost=cost, cases=cases,
                      config=cfg, created_at=datetime.now(timezone.utc).isoformat())


def _as_report(r: Any) -> EvalReport:
    if isinstance(r, EvalReport):
        return r
    if isinstance(r, (str, Path)):
        return EvalReport.model_validate_json(Path(r).read_text(encoding="utf-8"))
    return EvalReport.model_validate(r)


def check_thresholds(report: EvalReport | dict[str, Any], thresholds: dict[str, Any]) -> ThresholdResult:
    """Regression gate. ``{"faithfulness": 0.9}`` is a minimum; latency/cost/rate keys
    (``p95_ms``, ``cost_per_query_usd``, ``hallucination_rate``...) are maximums; ``{"min": x}``
    or ``{"max": x}`` sets the direction explicitly. Unknown metrics fail the gate.
    """
    flat = _as_report(report).flat()
    failures: list[str] = []
    checked: dict[str, dict[str, Any]] = {}
    for key, spec in (thresholds or {}).items():
        if isinstance(spec, dict):
            direction, limit = ("max", spec["max"]) if "max" in spec else ("min", spec.get("min"))
        else:
            direction = "max" if any(t in key for t in LOWER_IS_BETTER) else "min"
            limit = spec
        if limit is None:
            raise ConfigError(f"threshold for {key} needs a number or {{'min'|'max': number}}")
        value = flat.get(key)
        if value is None:
            failures.append(f"{key}: metric not in report")
            checked[key] = {"value": None, direction: limit, "passed": False}
            continue
        ok = value >= float(limit) if direction == "min" else value <= float(limit)
        checked[key] = {"value": value, direction: float(limit), "passed": ok}
        if not ok:
            failures.append(f"{key}={value:.4g} {'<' if direction == 'min' else '>'} {direction} {float(limit):.4g}")
    return ThresholdResult(passed=not failures, failures=failures, checked=checked)


def compare(reports: Sequence[EvalReport | dict[str, Any]], names: Sequence[str] | None = None) -> dict[str, Any]:
    """Side-by-side metrics of several reports with the best report per metric and deltas vs the first."""
    reps = [_as_report(r) for r in reports]
    labels = list(names or [r.name if r.name != "run" else f"run{i + 1}" for i, r in enumerate(reps)])
    flats = [r.flat() for r in reps]
    keys = sorted({k for f in flats for k in f})
    rows, best = [], {}
    for k in keys:
        vals = [f.get(k) for f in flats]
        present = [(v, i) for i, v in enumerate(vals) if v is not None]
        if present:
            lower = any(t in k for t in LOWER_IS_BETTER)
            best[k] = labels[(min(present) if lower else max(present))[1]]
        base = vals[0]
        rows.append({"metric": k, "values": dict(zip(labels, vals)),
                     "delta_vs_first": {lab: (round(v - base, 6) if v is not None and base is not None else None)
                                        for lab, v in zip(labels, vals)}})
    return {"reports": labels, "metrics": rows, "best": best}


def to_markdown(report: EvalReport) -> str:
    """Human-readable summary table of a report."""
    lines = [f"# Evaluation: {report.name} ({report.n} questions, k={report.k})", "", "| metric | value |",
             "|---|---|"]
    lines += [f"| {k} | {v:.4g} |" for k, v in report.flat().items()]
    bad = [c for c in report.cases if c.error or c.hallucinations]
    if bad:
        lines += ["", "## Flagged questions", ""]
        lines += [f"- {c.question}: {c.error or 'unsupported: ' + '; '.join(c.hallucinations)[:200]}" for c in bad]
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------ optional adapters
def _rows_for_frameworks(pipeline: Any, dataset: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for row in dataset:
        ans = pipeline.query(row["question"])
        out.append({"question": row["question"], "answer": ans.answer,
                    "contexts": [h.chunk.text for h in ans.hits], "ground_truth": row.get("ground_truth", "")})
    return out


def ragas_eval(pipeline: Any, dataset: Iterable[dict[str, Any]], metrics: list[Any] | None = None,
               **kwargs: Any) -> Any:
    """Evaluate with RAGAS (``pip install ragas``); needs a judge LLM configured for ragas (network)."""
    ragas = require("ragas", "ragas", "RAGAS evaluation")
    datasets = require("datasets", "datasets", "RAGAS evaluation")
    rows = _rows_for_frameworks(pipeline, dataset)
    ds = datasets.Dataset.from_list([{"user_input": r["question"], "response": r["answer"],
                                      "retrieved_contexts": r["contexts"], "reference": r["ground_truth"]}
                                     for r in rows])
    if metrics is None:
        from ragas.metrics import answer_relevancy, context_precision, context_recall, faithfulness
        metrics = [faithfulness, answer_relevancy, context_precision, context_recall]
    return ragas.evaluate(ds, metrics=metrics, **kwargs)


def deepeval_eval(pipeline: Any, dataset: Iterable[dict[str, Any]], metrics: list[Any] | None = None) -> Any:
    """Evaluate with DeepEval (``pip install deepeval``); its metrics call a judge LLM (network)."""
    deepeval = require("deepeval", "deepeval", "DeepEval evaluation")
    from deepeval.test_case import LLMTestCase
    rows = _rows_for_frameworks(pipeline, dataset)
    cases = [LLMTestCase(input=r["question"], actual_output=r["answer"], retrieval_context=r["contexts"],
                         expected_output=r["ground_truth"] or None) for r in rows]
    if metrics is None:
        from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric
        metrics = [FaithfulnessMetric(), AnswerRelevancyMetric()]
    return deepeval.evaluate(cases, metrics)
