"""SQLite checkpointing and the dependency-free ``FallbackGraph`` runner."""
from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable

from .nodes import END


class SQLiteCheckpointer:
    """Stores the state after every node: table ``checkpoints(thread_id, step, node, state, created_at)``."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = str(path) if path else ":memory:"
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        # an in-memory database lives as long as its connection; files get one connection per call
        self._mem = sqlite3.connect(":memory:", check_same_thread=False) if self.path == ":memory:" else None
        self._lock = threading.Lock()
        self._exec("CREATE TABLE IF NOT EXISTS checkpoints (thread_id TEXT NOT NULL, step INTEGER NOT NULL, "
                   "node TEXT NOT NULL, state TEXT NOT NULL, created_at REAL NOT NULL, "
                   "PRIMARY KEY (thread_id, step))")

    def _exec(self, sql: str, params: tuple[Any, ...] = (), fetch: bool = False) -> list[tuple[Any, ...]]:
        with self._lock:
            db = self._mem or sqlite3.connect(self.path)
            try:
                with db:
                    rows = db.execute(sql, params).fetchall() if fetch else (db.execute(sql, params) and [])
                return rows
            finally:
                if self._mem is None:
                    db.close()

    def save(self, thread_id: str, node: str, state: dict[str, Any]) -> int:
        """Append a checkpoint; returns its step number."""
        with self._lock:
            db = self._mem or sqlite3.connect(self.path)
            try:
                with db:
                    row = db.execute("SELECT COALESCE(MAX(step), -1) FROM checkpoints WHERE thread_id = ?",
                                     (thread_id,)).fetchone()
                    step = int(row[0]) + 1
                    db.execute("INSERT INTO checkpoints VALUES (?, ?, ?, ?, ?)",
                               (thread_id, step, node, json.dumps(state, default=str), time.time()))
            finally:
                if self._mem is None:
                    db.close()
        return step

    def load(self, thread_id: str) -> dict[str, Any] | None:
        """Latest state of a thread, or None."""
        rows = self._exec("SELECT state FROM checkpoints WHERE thread_id = ? ORDER BY step DESC LIMIT 1",
                          (thread_id,), fetch=True)
        return json.loads(rows[0][0]) if rows else None

    def history(self, thread_id: str) -> list[dict[str, Any]]:
        """All checkpoints of a thread, oldest first: {step, node, created_at}."""
        rows = self._exec("SELECT step, node, created_at FROM checkpoints WHERE thread_id = ? ORDER BY step",
                          (thread_id,), fetch=True)
        return [{"step": s, "node": n, "created_at": t} for s, n, t in rows]

    def close(self) -> None:
        """Close the in-memory connection (file databases are closed after every call)."""
        mem = getattr(self, "_mem", None)
        if mem is not None:
            mem.close()  # idempotent

    def __del__(self) -> None:  # close the ":memory:" connection instead of leaking it (ResourceWarning)
        try:
            self.close()
        except Exception:  # noqa: BLE001 - interpreter shutdown
            pass


class FallbackGraph:
    """Runs the workflow's node functions in order (with the same routing) when LangGraph is not installed."""

    def __init__(self, nodes: dict[str, Callable[[dict[str, Any]], dict[str, Any]]],
                 edges: dict[str, str | Callable[[dict[str, Any]], str]],
                 entry: Callable[[dict[str, Any]], str], checkpointer: SQLiteCheckpointer | None = None,
                 max_steps: int = 50) -> None:
        self.nodes, self.edges, self.entry = nodes, edges, entry
        self.checkpointer = checkpointer or SQLiteCheckpointer()
        self.max_steps = max_steps

    def invoke(self, inputs: dict[str, Any], thread_id: str | None = None,
               config: dict[str, Any] | None = None) -> dict[str, Any]:
        """Run (or resume) a thread; returns the final state."""
        thread_id = thread_id or ((config or {}).get("configurable") or {}).get("thread_id") or uuid.uuid4().hex
        state: dict[str, Any] = {**(self.checkpointer.load(thread_id) or {}), **inputs, "thread_id": thread_id}
        if "question" not in state:
            raise ValueError("input needs 'question' (or a thread_id with a saved run to resume)")
        node = self.entry(state)
        for _ in range(self.max_steps):
            if node == END:
                break
            state.update(self.nodes[node](state))
            self.checkpointer.save(thread_id, node, state)
            nxt = self.edges[node]
            node = nxt(state) if callable(nxt) else nxt
        else:
            raise RuntimeError(f"workflow did not finish within {self.max_steps} steps")
        return state

    def get_state(self, thread_id: str) -> dict[str, Any] | None:
        """Latest checkpointed state of a thread."""
        return self.checkpointer.load(thread_id)
