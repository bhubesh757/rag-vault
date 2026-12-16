"""PostgreSQL + pgvector store (psycopg 3).

Table ``{table}(namespace, id, doc_id, chunk jsonb, metadata jsonb, embedding vector(dim))``
with an HNSW cosine index and a GIN index on metadata. Filters compile to
``metadata @> '{"k": v}'`` / ``metadata @> '{"k": [v]}'`` predicates inside the
same SQL query as the ANN search; ``hnsw.iterative_scan`` is enabled (pgvector
>= 0.8) so filtered queries still return k rows. DSN from ``PG_DSN``.
"""
from __future__ import annotations

import os
import re
from typing import Any, Iterator

from .._optional import require
from ..errors import ConfigError, StoreError
from ..models import Chunk, SearchHit
from .base import Filter, VectorStore, hit, validate_filter


class PgVectorStore(VectorStore):
    backend = "pgvector"

    def __init__(self, dsn: str | None = None, table: str = "ragkit_chunks", dim: int | None = None,
                 conn: Any = None, **_: Any) -> None:
        self.psycopg = require("psycopg", "psycopg[binary]", "the pgvector store")
        self.sql = require("psycopg.sql", "psycopg[binary]")
        self.Json = require("psycopg.types.json", "psycopg[binary]").Jsonb
        pgv = require("pgvector.psycopg", "pgvector", "the pgvector store")
        self.np = require("numpy", "numpy", "the pgvector store")
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,62}", table):
            raise ConfigError(f"invalid table name: {table!r}")
        self.table = table
        dsn = dsn or os.environ.get("PG_DSN")
        if conn is None and not dsn:
            raise ConfigError("PG_DSN is not set")
        self.conn = conn or self.psycopg.connect(dsn, autocommit=True)
        self.conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        pgv.register_vector(self.conn)
        try:
            self.conn.execute("SET hnsw.iterative_scan = relaxed_order")
        except Exception:  # noqa: BLE001 - pgvector < 0.8
            pass
        self.dim = dim
        self._ready = False

    def _t(self) -> Any:
        return self.sql.Identifier(self.table)

    def _ensure(self, dim: int) -> None:
        if self._ready:
            return
        S = self.sql.SQL
        self.conn.execute(S("CREATE TABLE IF NOT EXISTS {} (namespace text NOT NULL, id text NOT NULL, doc_id text, "
                            "chunk jsonb NOT NULL, metadata jsonb NOT NULL, embedding vector({}) NOT NULL, "
                            "PRIMARY KEY (namespace, id))").format(self._t(), self.sql.Literal(int(dim))))
        self.conn.execute(S("CREATE INDEX IF NOT EXISTS {} ON {} USING hnsw (embedding vector_cosine_ops)").format(
            self.sql.Identifier(self.table + "_hnsw"), self._t()))
        self.conn.execute(S("CREATE INDEX IF NOT EXISTS {} ON {} USING gin (metadata jsonb_path_ops)").format(
            self.sql.Identifier(self.table + "_meta"), self._t()))
        self._ready = True

    def _where(self, flt: Filter) -> tuple[Any, list[Any]]:
        parts, params = [], []
        for k, want in flt.items():
            vals = list(want) if isinstance(want, (list, tuple, set)) else [want]
            ors = []
            for v in vals:
                ors.append(self.sql.SQL("metadata @> %s OR metadata @> %s"))
                params += [self.Json({k: v}), self.Json({k: [v]})]
            parts.append(self.sql.SQL("(") + self.sql.SQL(" OR ").join(ors) + self.sql.SQL(")"))
        if not parts:
            return self.sql.SQL("TRUE"), []
        return self.sql.SQL(" AND ").join(parts), params

    def upsert(self, chunks: list[Chunk], vectors: list[list[float]], namespace: str = "default") -> int:
        self._check(chunks, vectors)
        if not chunks:
            return 0
        self._ensure(len(vectors[0]))
        q = self.sql.SQL("INSERT INTO {} (namespace, id, doc_id, chunk, metadata, embedding) VALUES (%s,%s,%s,%s,%s,%s) "
                         "ON CONFLICT (namespace, id) DO UPDATE SET doc_id=EXCLUDED.doc_id, chunk=EXCLUDED.chunk, "
                         "metadata=EXCLUDED.metadata, embedding=EXCLUDED.embedding").format(self._t())
        rows = [(namespace, c.id, c.doc_id, self.Json(c.model_dump(exclude={"metadata"})), self.Json(c.metadata),
                 self.np.asarray(v, dtype="float32")) for c, v in zip(chunks, vectors)]
        with self.conn.cursor() as cur:
            cur.executemany(q, rows)
        return len(rows)

    def delete(self, ids: list[str], namespace: str = "default") -> int:
        if not ids:
            return 0
        cur = self.conn.execute(self.sql.SQL("DELETE FROM {} WHERE namespace=%s AND id = ANY(%s)").format(self._t()),
                                (namespace, list(ids)))
        return cur.rowcount

    def delete_where(self, flt: Filter, namespace: str = "default") -> int:
        flt = validate_filter(flt)
        if not flt:
            raise StoreError("delete_where needs a non-empty filter")
        where, params = self._where(flt)
        cur = self.conn.execute(self.sql.SQL("DELETE FROM {} WHERE namespace=%s AND ").format(self._t()) + where,
                                [namespace, *params])
        return cur.rowcount

    def _row_chunk(self, chunk: dict[str, Any], md: dict[str, Any]) -> Chunk:
        return Chunk(**{**chunk, "metadata": md})

    def search(self, vector: list[float], k: int = 5, filter: Filter | None = None,  # noqa: A002
               namespace: str = "default") -> list[SearchHit]:
        flt = validate_filter(filter)
        if k <= 0:
            return []
        self._ensure(len(vector))
        where, params = self._where(flt)
        v = self.np.asarray(vector, dtype="float32")
        q = (self.sql.SQL("SELECT chunk, metadata, 1 - (embedding <=> %s) AS score FROM {} WHERE namespace=%s AND ")
             .format(self._t()) + where + self.sql.SQL(" ORDER BY embedding <=> %s LIMIT %s"))
        rows = self.conn.execute(q, [v, namespace, *params, v, int(k)]).fetchall()
        return [hit(self._row_chunk(c, md), float(s), r) for r, (c, md, s) in enumerate(rows)]

    def count(self, namespace: str = "default") -> int:
        try:
            (n,) = self.conn.execute(self.sql.SQL("SELECT COUNT(*) FROM {} WHERE namespace=%s").format(self._t()),
                                     (namespace,)).fetchone()
        except self.psycopg.errors.UndefinedTable:
            return 0
        return int(n)

    def get(self, ids: list[str], namespace: str = "default") -> list[Chunk]:
        rows = self.conn.execute(self.sql.SQL("SELECT id, chunk, metadata FROM {} WHERE namespace=%s AND id = ANY(%s)")
                                 .format(self._t()), (namespace, list(ids))).fetchall()
        by = {i: self._row_chunk(c, md) for i, c, md in rows}
        return [by[i] for i in ids if i in by]

    def namespaces(self) -> list[str]:
        try:
            rows = self.conn.execute(self.sql.SQL("SELECT DISTINCT namespace FROM {}").format(self._t())).fetchall()
        except self.psycopg.errors.UndefinedTable:
            return []
        return sorted(r[0] for r in rows)

    def export(self, namespace: str = "default") -> Iterator[tuple[Chunk, list[float]]]:
        with self.conn.cursor(name="ragkit_export") if not self.conn.autocommit else self.conn.cursor() as cur:
            cur.execute(self.sql.SQL("SELECT chunk, metadata, embedding FROM {} WHERE namespace=%s ORDER BY id")
                        .format(self._t()), (namespace,))
            for c, md, e in cur:
                yield self._row_chunk(c, md), [float(x) for x in e]

    def close(self) -> None:
        self.conn.close()
