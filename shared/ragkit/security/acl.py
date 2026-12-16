"""Access control: build the mandatory search filter for a caller and test tenant isolation."""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from ..errors import SecurityError
from ..models import Chunk
from ..vectorstores.base import Filter

PUBLIC_GROUP = "all"


def filter_for_user(groups: list[str] | None, tenant: str | None, base: Filter | None = None) -> Filter:
    """Merge a caller's identity into a search filter.

    - ``tenant`` always overrides any ``tenant`` key in ``base`` (callers cannot widen it).
    - ``groups``: the chunk's ``acl`` must contain one of the groups or ``"all"``.
    - A base ``acl`` key is intersected with the caller's groups, never widened.
    """
    flt: Filter = dict(base or {})
    if tenant is not None:
        if not str(tenant).strip():
            raise SecurityError("empty tenant")
        flt["tenant"] = tenant
    if groups is not None:
        allowed = list(dict.fromkeys([*groups, PUBLIC_GROUP]))
        if "acl" in flt:
            req = flt["acl"] if isinstance(flt["acl"], list) else [flt["acl"]]
            allowed = [g for g in req if g in allowed]
            if not allowed:
                allowed = ["__no_access__"]
        flt["acl"] = allowed
    return flt


def can_read(chunk: Chunk, groups: list[str] | None, tenant: str | None) -> bool:
    """Post-retrieval check (defence in depth) mirroring :func:`filter_for_user`."""
    md = chunk.metadata
    if tenant is not None and md.get("tenant") != tenant:
        return False
    if groups is not None:
        acl = md.get("acl")
        acl = acl if isinstance(acl, list) else [acl] if acl else []
        if not set(acl) & {*groups, PUBLIC_GROUP}:
            return False
    return True


class IsolationReport(BaseModel):
    passed: bool
    queries: int = 0
    leaks: list[dict[str, Any]] = Field(default_factory=list)
    per_tenant_hits: dict[str, int] = Field(default_factory=dict)


def _store_dim(store: Any, namespace: str) -> int | None:
    """Vector width held by ``store`` in ``namespace`` (None when unknown or empty)."""
    try:
        for _chunk, vec in store.export(namespace):
            return len(vec)
    except Exception:  # noqa: BLE001 - not every backend can export
        return None
    return None


def assert_tenant_isolation(store: Any, tenants: list[str], embedder: Any = None, queries: list[str] | None = None,
                            namespace: str = "default", k: int = 10, raise_on_leak: bool = False) -> IsolationReport:
    """Query as each tenant and verify every hit belongs to that tenant.

    Uses each tenant's own chunk texts as queries too, so a leak shows up when
    another tenant has near-identical content.
    """
    from ..embeddings.base import HashEmbedder

    emb = embedder or HashEmbedder(dim=_store_dim(store, namespace) or 256)
    all_chunks = store.chunks(namespace)
    leaks: list[dict[str, Any]] = []
    per: dict[str, int] = {}
    n = 0
    for t in tenants:
        own = [c.text[:200] for c in all_chunks if c.metadata.get("tenant") != t][:5]
        qs = list(queries or []) + own
        per[t] = 0
        for q in qs:
            n += 1
            for h in store.search(emb.embed_query(q), k=k, filter={"tenant": t}, namespace=namespace):
                per[t] += 1
                if h.chunk.metadata.get("tenant") != t:
                    leaks.append({"as_tenant": t, "query": q[:80], "chunk_id": h.chunk.id,
                                  "chunk_tenant": h.chunk.metadata.get("tenant")})
    rep = IsolationReport(passed=not leaks, queries=n, leaks=leaks, per_tenant_hits=per)
    if leaks and raise_on_leak:
        raise SecurityError(f"tenant isolation failed: {len(leaks)} cross-tenant hits")
    return rep
