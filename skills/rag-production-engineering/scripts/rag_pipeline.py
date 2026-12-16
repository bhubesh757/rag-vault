#!/usr/bin/env python3
"""Run the end-to-end RAG pipeline (ingest, hybrid retrieve, rerank, answer with citations) on a folder of documents.

Examples:
    python3 rag_pipeline.py --docs ../../../shared/sample_corpus "How long do customers have to return unopened hardware?" --mock
    python3 rag_pipeline.py --docs docs/ "What is the restocking fee?" --config ../data/config.json --mock --stream
    python3 rag_pipeline.py --docs docs/ "Who is the CEO?" --config prod.json --json
    python3 rag_pipeline.py --docs docs/ "refund window" --mock --tenant acme --groups support --show-context

--mock forces the deterministic mock embedder and LLM (no network, no keys),
whatever the config says. Without it, providers come from --config
(OPENAI_API_KEY, ANTHROPIC_API_KEY, AZURE_OPENAI_* from the environment).
--index saves/loads the vector store so later runs skip ingestion.
"""
import _bootstrap  # noqa: F401

import argparse
import sys
from pathlib import Path

import _cli


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("question")
    ap.add_argument("--docs", help="file or folder to ingest (optional when --index exists)")
    ap.add_argument("--config", help="RAGConfig JSON/YAML")
    ap.add_argument("--mock", action="store_true", help="mock embedder + LLM, no network")
    ap.add_argument("--stream", action="store_true", help="stream the answer token by token")
    ap.add_argument("--index", help="save/load the vector store here (memory backend: a .json file)")
    ap.add_argument("--namespace", default="default")
    ap.add_argument("--tenant")
    ap.add_argument("--groups", help="comma-separated groups of the asking user (ACL filter)")
    ap.add_argument("--filter", action="append", metavar="KEY=VALUE")
    ap.add_argument("--k", type=int)
    ap.add_argument("--show-context", action="store_true", help="print the retrieved chunks")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    rag = _cli.build_pipeline(a.config, a.mock)
    groups = [g.strip() for g in a.groups.split(",")] if a.groups else None
    report = None
    if a.index and Path(a.index).exists():
        rag.load(a.index)
    if a.docs:
        if not Path(a.docs).exists():
            raise FileNotFoundError(f"--docs not found: {a.docs}")
        report = rag.ingest(a.docs, namespace=a.namespace, tenant=a.tenant)
        if a.index:
            rag.save(a.index)
    if rag.store.count(a.namespace) == 0:
        raise ValueError("nothing indexed: pass --docs (or an existing --index)")
    kw = dict(filter=_cli.parse_filter(a.filter), namespace=a.namespace, user_groups=groups, tenant=a.tenant, k=a.k)
    if a.stream and not a.json:
        ans = None
        for piece in rag.stream(a.question, include_answer=True, **kw):
            if isinstance(piece, str):
                sys.stdout.write(piece)
                sys.stdout.flush()
            else:
                ans = piece
        print()
    else:
        ans = rag.query(a.question, **kw)
    if a.json:
        _cli.dump({"question": a.question, "answer": ans.answer if ans else None,
                   "citations": [c.model_dump() for c in ans.citations] if ans else [],
                   "hits": [_cli.hit_row(h) for h in ans.hits] if ans else [], "usage": ans.usage if ans else {},
                   "latency_ms": ans.latency_ms if ans else None, "flags": ans.flags if ans else [],
                   "ingest": report.model_dump() if report else None, "pipeline": rag.stats(a.namespace)})
        return 0
    if not a.stream:
        print(ans.answer)
    if ans is not None:
        if ans.citations:
            print("\nsources:")
            for c in ans.citations:
                print(f"  [{c.chunk_id}] {c.source}")
        if a.show_context:
            print("\ncontext:")
            _cli.print_hits(ans.hits)
        u = ans.usage
        print(f"\n{ans.latency_ms:.0f} ms, tokens in/out {u.get('input_tokens', 0):.0f}/{u.get('output_tokens', 0):.0f}, "
              f"cost ${u.get('cost_usd', 0):.5f}" + (f", flags {ans.flags}" if ans.flags else ""))
    if report:
        print(f"ingested {report.documents} documents, {report.chunks} chunks"
              + (f", quarantined {report.quarantined}" if report.quarantined else ""), file=sys.stderr)
    return 0


if __name__ == "__main__":
    _cli.run(main)
