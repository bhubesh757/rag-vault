#!/usr/bin/env python3
"""Run every rag-vault CLI once against the bundled sample data, then the test suites.

    python3 tests/selftest.py            # all checks
    python3 tests/selftest.py -k chunk   # only checks whose name contains "chunk"
    python3 tests/selftest.py -v         # show output of passing checks too
    python3 tests/selftest.py --no-unit  # CLI checks only (skip unit, integration and example tests)

No API keys and no network: every model call uses --mock. Checks that need an
optional package (faiss-cpu, chromadb, qdrant-client, fastapi, langgraph, ...)
are skipped when it isn't installed:
    pip install -r requirements-optional.txt
Everything runs in a temporary folder, so the repo stays clean. Exit code 1
when any check fails.
"""
import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
S = ROOT / "skills"
CORPUS = ROOT / "shared" / "sample_corpus"
EVAL = CORPUS / "eval.jsonl"
PY = sys.executable


def has(mod):
    try:
        return importlib.util.find_spec(mod) is not None
    except (ImportError, ValueError):
        return False


def sc(skill, name):
    return str(S / skill / "scripts" / name)


def show(path):
    """Command that prints a file (portable `cat`)."""
    return [PY, "-c", "import sys; print(open(sys.argv[1], encoding='utf-8').read())", path]


def data(skill, *names):
    """First existing file among ``names`` in skills/<skill>/data (glob patterns allowed)."""
    d = S / skill / "data"
    for n in names:
        hits = sorted(d.glob(n)) if any(ch in n for ch in "*?[") else ([d / n] if (d / n).exists() else [])
        if hits:
            return str(hits[0])
    return str(d / names[0])  # missing: the check fails and names the file


C = str(CORPUS)
DOC = str(CORPUS / "refund_policy.md")
ARCH, ING, CH, EMB, VDB, RET, PR, GR, AG, EV, PROD, SEC = (
    "rag-architecture-design", "rag-document-ingestion", "rag-chunking-engineering", "rag-embedding-engineering",
    "rag-vector-database", "rag-retrieval-optimization", "rag-prompt-engineering", "rag-graph-engineering",
    "rag-agentic-workflows", "rag-evaluation-benchmarking", "rag-production-engineering",
    "rag-security-engineering")
Q = "How long do customers have to return unopened hardware?"

# (name, [commands], expected exit code of the LAST command (None = any), required module or None,
#  text that must appear in the combined output)
CHECKS = [
    # rag-architecture-design
    ("architect recommend", [[PY, sc(ARCH, "rag_architect.py"), "recommend", "--requirements",
                              data(ARCH, "requirements*.json", "*.json"), "--json"]], 0, None, "pattern"),
    ("architect diagram (every pattern)", [[PY, sc(ARCH, "rag_architect.py"), "diagram", "--pattern", p]
                                           for p in ["basic", "advanced", "hybrid", "agentic", "graph", "multimodal",
                                                     "hierarchical", "enterprise", "streaming", "multi-tenant"]],
     0, None, "flowchart"),
    ("architect estimate", [[PY, sc(ARCH, "rag_architect.py"), "estimate", "--docs", "10000", "--avg-pages", "12",
                             "--queries-per-day", "50000"]], 0, None, ""),
    # rag-document-ingestion
    ("document loader", [[PY, sc(ING, "document_loader.py"), C, "--recursive", "--json"]], 0, None, "refund_policy.md"),
    ("document parser (tables)", [[PY, sc(ING, "document_parser.py"), str(CORPUS / "products.md"), "--tables", "--json"]],
     0, None, ""),
    ("metadata extractor", [[PY, sc(ING, "metadata_extractor.py"), C, "--json"]], 0, None, "sha256"),
    ("document cleaner", [[PY, sc(ING, "document_cleaner.py"), data(ING, "messy*", "*.txt", "*.md"), "--out", "clean.txt"],
                          show("clean.txt")], 0, None, ""),
    ("deduplicator", [[PY, sc(ING, "deduplicator.py"), data(ING, "dup*", "duplicates*", "."), "--threshold", "0.8",
                       "--json"]], 0, None, ""),
    ("ingest pipeline (incremental)", [
        [PY, sc(ING, "ingest_pipeline.py"), C, "--manifest", "m.json", "--store-path", "idx.json", "--retries", "2"],
        [PY, sc(ING, "ingest_pipeline.py"), C, "--manifest", "m.json", "--store-path", "idx.json", "--retries", "2"]],
     0, None, "unchanged"),
    # rag-chunking-engineering
    ("chunking strategies list", [[PY, sc(CH, "chunking_engine.py"), "--list"]], 0, None, "parent_child"),
    ("chunking engine (every strategy)", [[PY, sc(CH, "chunking_engine.py"), DOC, "--strategy", s, "--size", "300",
                                           "--overlap", "30", "--json"]
                                          for s in ["fixed", "recursive", "token", "semantic", "structure", "markdown",
                                                    "parent_child", "sliding_window", "table", "code"]], 0, None, "#0"),
    ("chunk visualizer html", [[PY, sc(CH, "chunk_visualizer.py"), DOC, "--strategy", "recursive", "--html", "viz.html"],
                               show("viz.html")], 0, None, "<"),
    ("token analyzer", [[PY, sc(CH, "token_analyzer.py"), C, "--model", "cl100k_base", "--price-per-1k", "0.0001"]],
     0, None, ""),
    ("chunk compare", [[PY, sc(CH, "chunk_compare.py"), DOC, "--strategies", "fixed,recursive,markdown", "--queries",
                        data(CH, "queries*.jsonl", "*.jsonl"), "--k", "5"]], 0, None, "recall"),
    # rag-embedding-engineering
    ("embedding generator (mock + cache)", [
        [PY, sc(EMB, "embedding_generator.py"), C, "--provider", "mock", "--batch", "16", "--cache", "emb.db",
         "--out", "vectors.jsonl"],
        [PY, sc(EMB, "embedding_generator.py"), C, "--provider", "mock", "--batch", "16", "--cache", "emb.db",
         "--out", "vectors.jsonl"]], 0, None, ""),
    ("embedding benchmark", [[PY, sc(EMB, "embedding_benchmark.py"), "--providers", "mock", "--queries",
                              data(EMB, "queries*.jsonl", "*.jsonl"), "--docs", C, "--k", "5"]], 0, None, ""),
    # rag-vector-database
    ("vector store memory (index/search/count/delete/backup/restore)", [
        [PY, sc(VDB, "vector_store.py"), "--backend", "memory", "--path", "mem.json", "index", C],
        [PY, sc(VDB, "vector_store.py"), "--backend", "memory", "--path", "mem.json", "count"],
        [PY, sc(VDB, "vector_store.py"), "--backend", "memory", "--path", "mem.json", "search", "restocking fee"],
        [PY, sc(VDB, "vector_store.py"), "--backend", "memory", "--path", "mem.json", "backup", "bk.json"],
        [PY, sc(VDB, "vector_store.py"), "--backend", "memory", "--path", "mem2.json", "restore", "bk.json"],
        [PY, sc(VDB, "vector_store.py"), "--backend", "memory", "--path", "mem2.json", "search", "restocking fee"]],
     0, None, "refund_policy"),
    ("vector store memory filter + namespace", [
        [PY, sc(VDB, "vector_store.py"), "--backend", "memory", "--path", "ns.json", "index", C, "--namespace", "n1"],
        [PY, sc(VDB, "vector_store.py"), "--backend", "memory", "--path", "ns.json", "search", "restocking fee",
         "--namespace", "n1", "--filter", "format=md"]], 0, None, ""),
    ("vector store delete", [
        [PY, sc(VDB, "vector_store.py"), "--backend", "memory", "--path", "del.json", "index", C],
        [PY, sc(VDB, "vector_store.py"), "--backend", "memory", "--path", "del.json", "delete", "does-not-exist#0"]],
     0, None, ""),
    ("vector store faiss", [[PY, sc(VDB, "vector_store.py"), "--backend", "faiss", "--path", "fa", "index", C],
                            [PY, sc(VDB, "vector_store.py"), "--backend", "faiss", "--path", "fa", "search",
                             "restocking fee"]], 0, "faiss", "refund_policy"),
    ("vector store chroma", [[PY, sc(VDB, "vector_store.py"), "--backend", "chroma", "--path", "ch", "index", C],
                             [PY, sc(VDB, "vector_store.py"), "--backend", "chroma", "--path", "ch", "search",
                              "restocking fee"]], 0, "chromadb", "refund_policy"),
    ("vector store qdrant", [[PY, sc(VDB, "vector_store.py"), "--backend", "qdrant", "--path", "qd", "index", C],
                             [PY, sc(VDB, "vector_store.py"), "--backend", "qdrant", "--path", "qd", "search",
                              "restocking fee"]], 0, "qdrant_client", "refund_policy"),
    ("vector store missing backend -> exit 3", [[PY, sc(VDB, "vector_store.py"), "--backend", "pinecone", "--path", "pc",
                                                 "count"]], None if has("pinecone") else 3, None, "pip install"),
    ("vectordb benchmark", [[PY, sc(VDB, "vectordb_benchmark.py"), "--backends", "memory", "--n", "300", "--dim", "32",
                             "--k", "5"]], 0, None, "recall"),
    ("vectordb benchmark (all local backends)", [[PY, sc(VDB, "vectordb_benchmark.py"), "--backends",
                                                  "memory,faiss,chroma,qdrant", "--n", "300", "--dim", "32", "--k", "5"]],
     0, "faiss", "recall"),
    # rag-retrieval-optimization
    ("retriever dense", [[PY, sc(RET, "retriever.py"), "--docs", C, Q, "--mode", "dense"]], 0, None, "refund_policy"),
    ("retriever bm25", [[PY, sc(RET, "retriever.py"), "--docs", C, Q, "--mode", "bm25"]], 0, None, "refund_policy"),
    ("hybrid search rrf", [[PY, sc(RET, "hybrid_search.py"), "--docs", C, Q, "--fusion", "rrf"]], 0, None, "refund_policy"),
    ("hybrid search weighted + filter", [[PY, sc(RET, "hybrid_search.py"), "--docs", C, Q, "--fusion", "weighted",
                                          "--filter", "format=md"]], 0, None, ""),
    ("reranker lexical", [[PY, sc(RET, "reranker.py"), "--docs", C, Q, "--reranker", "lexical", "--candidates", "30",
                           "--top", "5"]], 0, None, "refund_policy"),
    ("reranker llm (mock)", [[PY, sc(RET, "reranker.py"), "--docs", C, Q, "--reranker", "llm", "--mock"]], 0, None, ""),
    ("query rewriter (every mode)", [[PY, sc(RET, "query_rewriter.py"), "what about opened ones?", "--history",
                                      data(RET, "history*.json", "*.json"), "--mode", m, "--mock"]
                                     for m in ["rewrite", "multi", "decompose", "hyde"]], 0, None, ""),
    ("context builder", [[PY, sc(RET, "context_builder.py"), "--docs", C, Q, "--max-tokens", "400", "--compress"]],
     0, None, "["),
    ("retrieval debugger", [[PY, sc(RET, "retrieval_debugger.py"), "--docs", C, "--queries",
                             data(RET, "queries*.jsonl", "*.jsonl", "eval*.jsonl")]], 0, None, ""),
    # rag-prompt-engineering
    ("prompt list/show/render/check", [
        [PY, sc(PR, "prompt_render.py"), "list"],
        [PY, sc(PR, "prompt_render.py"), "show", "architecture.design-rag-system"],
        [PY, sc(PR, "prompt_render.py"), "render", "architecture.design-rag-system", "--var", "document_count=10000",
         "--var", "document_formats=pdf", "--var", "queries_per_day=5000", "--var", "cloud_provider=aws",
         "--var", "vector_database=qdrant", "--var", "llm_provider=anthropic"],
        [PY, sc(PR, "prompt_render.py"), "check"]], 0, None, ""),
    ("codex adapter index up to date", [[PY, str(ROOT / "adapters" / "codex" / "build_codex_index.py"), "--check"]],
     0, "__file__:" + str(ROOT / "adapters" / "codex" / "build_codex_index.py"), "OK"),
    # rag-graph-engineering
    ("graph builder + query", [
        [PY, sc(GR, "graph_builder.py"), "--docs", C, "--out", "kg.json", "--mermaid", "kg.md"],
        show("kg.md"),
        [PY, sc(GR, "graph_query.py"), "--graph", "kg.json", "--docs", C, "Who is the CEO of Northwind Robotics?",
         "--hops", "2", "--mock"]], 0, None, "Maya Chen"),
    ("graph builder neo4j (missing -> exit 3)", [[PY, sc(GR, "graph_builder.py"), "--docs", C, "--out", "kg2.json",
                                                  "--neo4j"]], None if has("neo4j") else 3, None, ""),
    # rag-agentic-workflows
    ("agentic rag (mock)", [[PY, sc(AG, "agentic_rag.py"), "--docs", C, Q, "--mock"]], 0, None, "30 days"),
    ("agentic rag checkpoint + approve", [
        [PY, sc(AG, "agentic_rag.py"), "--docs", C, Q, "--mock", "--checkpoint", "cp.db", "--thread", "t1"],
        [PY, sc(AG, "agentic_rag.py"), "--docs", C, Q, "--mock", "--checkpoint", "cp.db", "--thread", "t1",
         "--approve"]], 0, None, ""),
    # rag-evaluation-benchmarking
    ("rag evaluator (mock + thresholds)", [[PY, sc(EV, "rag_evaluator.py"), "--docs", C, "--dataset", str(EVAL), "--mock",
                                            "--thresholds", data(EV, "thresholds*.json"), "--out", "report.json"],
                                           show("report.json")], 0, None, "recall"),
    ("rag benchmark (configs)", [[PY, sc(EV, "rag_benchmark.py"), "--docs", C, "--dataset", str(EVAL), "--configs",
                                  ",".join(sorted(str(p) for p in (S / EV / "data").glob("config*.json"))[:2])
                                  or data(EV, "config*.json"), "--mock"]], 0, None, ""),
    # rag-production-engineering
    ("rag pipeline (mock)", [[PY, sc(PROD, "rag_pipeline.py"), "--docs", C, Q, "--mock"]], 0, None, "30 days"),
    ("rag pipeline (stream + config)", [[PY, sc(PROD, "rag_pipeline.py"), "--docs", C, Q, "--mock", "--stream",
                                         "--config", data(PROD, "config*.json", "*.json")]], 0, None, "30"),
    ("rag api smoke", [[PY, sc(PROD, "rag_api.py"), "smoke"]], 0, "fastapi", ""),
    ("rag monitor demo", [[PY, sc(PROD, "rag_monitor.py"), "demo"]], 0, None, "p95"),
    ("rag monitor log + alerts", [[PY, sc(PROD, "rag_monitor.py"), "--log", data(PROD, "requests*.jsonl", "*.jsonl"),
                                   "--alerts", data(PROD, "alerts*.json")]], None, None, "p95"),
    # rag-security-engineering
    ("security scan (sample corpus is clean)", [[PY, sc(SEC, "rag_security_scan.py"), C, "--json"]], 0, None, ""),
    ("security scan (planted injection found)", [[PY, sc(SEC, "rag_security_scan.py"),
                                                  str(S / SEC / "data"), "--json"]], 1, None, "injection"),
    ("tenant isolation", [[PY, sc(SEC, "tenant_isolation_test.py"), "--backend", "memory"]], 0, None, ""),
    # bad input -> exit 2
    ("bad input -> exit 2", [[PY, sc(CH, "chunking_engine.py"), DOC, "--strategy", "no-such-strategy"]], 2, None, ""),
    # installer
    ("skill installer (installed CLI runs outside repo)", [
        [PY, str(ROOT / "install_skills.py"), "install", "all", "--dest", "installed"],
        [PY, "installed/rag-chunking-engineering/scripts/chunking_engine.py", "--list"]], 0, None, "recursive"),
]

EXAMPLES = sorted((ROOT / "examples").glob("*/run.py")) if (ROOT / "examples").exists() else []
for ex in EXAMPLES:
    CHECKS.append((f"example {ex.parent.name} --mock", [[PY, str(ex), "--mock"]], 0, None, ""))
if not any(ex.parent.name == "pdf-knowledge-assistant" for ex in EXAMPLES):
    CHECKS.append(("example pdf-knowledge-assistant --mock",
                   [[PY, str(ROOT / "examples" / "pdf-knowledge-assistant" / "run.py"), "--mock"]], 0, "__file__:" +
                   str(ROOT / "examples" / "pdf-knowledge-assistant" / "run.py"), ""))

# test suites run from the repository root (cwd = ROOT); "OK" must appear in unittest's summary
SUITES = [("unit tests", [[PY, "-m", "unittest", "discover", "-s", "tests/unit", "-t", "."]], 0, None, "OK"),
          ("integration tests", [[PY, "-m", "unittest", "discover", "-s", "tests/integration", "-t", "."]],
           0, None, "OK")]
for _t in sorted((ROOT / "examples").glob("*/tests")) if (ROOT / "examples").exists() else []:
    SUITES.append((f"example {_t.parent.name} tests",
                   [[PY, "-m", "unittest", "discover", "-s", str(_t.relative_to(ROOT))]], 0, None, "OK"))
SUITE_NAMES = {name for name, *_ in SUITES}


def need_ok(need):
    """(ok, reason). ``need`` is a module name or "__file__:<path>" (skip when the file is missing)."""
    if not need:
        return True, ""
    if need.startswith("__file__:"):
        p = need.split(":", 1)[1]
        return Path(p).exists(), f"{Path(p).relative_to(ROOT)} not present"
    return has(need), f"pip install {need.replace('_', '-')}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-k", help="only run checks whose name contains this")
    ap.add_argument("-v", action="store_true", help="show the output of passing checks too")
    ap.add_argument("--no-unit", action="store_true",
                    help="skip the test suites (unit, integration, examples' tests); run only the CLI checks")
    ap.add_argument("--json", action="store_true", help="print a JSON summary at the end")
    a = ap.parse_args()
    passed = failed = skipped = 0
    results = []
    work = Path(tempfile.mkdtemp(prefix="ragvault-selftest-"))
    env = {k: v for k, v in os.environ.items() if k not in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY",
                                                           "AZURE_OPENAI_API_KEY", "PINECONE_API_KEY", "PG_DSN",
                                                           "RAG_VAULT_HOME", "PYTHONPATH")}
    env.update({"PYTHONDONTWRITEBYTECODE": "1", "RAGKIT_LOG_LEVEL": "ERROR", "MOCK_LLM": "1", "RAGKIT_OFFLINE": "1"})
    checks = CHECKS + ([] if a.no_unit else SUITES)
    try:
        for name, cmds, want, need, must in checks:
            if a.k and a.k.lower() not in name.lower():
                continue
            ok_need, why = need_ok(need)
            if not ok_need:
                print(f"SKIP  {name}  ({why})")
                skipped += 1
                results.append({"name": name, "status": "SKIP"})
                continue
            t0, out, rc, completed = time.time(), "", 0, True
            cwd = ROOT if name in SUITE_NAMES else work
            for cmd in cmds:
                try:
                    r = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=900)
                    out += r.stdout + r.stderr
                    rc = r.returncode
                except subprocess.TimeoutExpired:
                    out += f"\nTIMEOUT: {' '.join(map(str, cmd))}"
                    rc = -1
                if rc != 0 and cmd is not cmds[-1]:
                    completed = False  # an earlier step failed; report it
                    break
            ok = completed and (want is None or rc == want) and (must in out)
            print(f"{'PASS' if ok else 'FAIL'}  {name}  ({time.time() - t0:.1f}s, exit {rc})")
            if a.v or not ok:
                print("      " + "\n      ".join(out.strip().splitlines()[-15:]))
            passed += ok
            failed += not ok
            results.append({"name": name, "status": "PASS" if ok else "FAIL", "exit": rc})
    finally:
        shutil.rmtree(work, ignore_errors=True)
    print(f"\n{passed} passed, {failed} failed, {skipped} skipped")
    if a.json:
        print(json.dumps(results, indent=2))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
