"""Source validation for ingestion: URL allowlist + SSRF guard, and safe local paths."""
from __future__ import annotations

import ipaddress
import socket
from pathlib import Path
from urllib.parse import urlparse

from pydantic import BaseModel


class SourceCheck(BaseModel):
    allowed: bool
    reason: str = ""
    normalized: str = ""


def _host_allowed(host: str, allowlist: list[str]) -> bool:
    host = host.lower().rstrip(".")
    for entry in allowlist:
        e = entry.lower().strip()
        if e.startswith(("http://", "https://")):
            e = urlparse(e).hostname or ""
        e = e.lstrip("*.").rstrip(".")
        if e and (host == e or host.endswith("." + e)):
            return True
    return False


def _is_private(host: str) -> bool:
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror:
        return False  # unresolvable: the fetch will fail on its own
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast \
                or ip.is_unspecified:
            return True
    return False


def validate_source(url_or_path: str, allowlist: list[str] | None = None, *, resolve_dns: bool = True,
                    allow_private: bool = False) -> SourceCheck:
    """Decide whether a source may be ingested.

    URLs: http/https only, no credentials in the URL, host must be on ``allowlist``
    (domain or subdomain) when one is given, and must not resolve to a private,
    loopback or link-local address (SSRF guard) unless ``allow_private``.
    Paths: with an allowlist of directories, the resolved path (symlinks followed)
    must be inside one of them.
    """
    allowlist = allowlist or []
    s = url_or_path.strip()
    if "://" in s:
        u = urlparse(s)
        if u.scheme not in ("http", "https"):
            return SourceCheck(allowed=False, reason=f"scheme '{u.scheme}' not allowed (http/https only)")
        if u.username or u.password:
            return SourceCheck(allowed=False, reason="credentials in URL are not allowed")
        host = u.hostname or ""
        if not host:
            return SourceCheck(allowed=False, reason="URL has no host")
        if allowlist and not _host_allowed(host, allowlist):
            return SourceCheck(allowed=False, reason=f"host '{host}' is not on the allowlist")
        try:
            literal = ipaddress.ip_address(host)
            private = literal.is_private or literal.is_loopback or literal.is_link_local or literal.is_reserved
        except ValueError:
            private = resolve_dns and _is_private(host)
        if private and not allow_private:
            return SourceCheck(allowed=False, reason=f"host '{host}' resolves to a private/internal address")
        return SourceCheck(allowed=True, reason="ok", normalized=u.geturl())
    p = Path(s).expanduser()
    try:
        rp = p.resolve(strict=False)
    except (OSError, RuntimeError) as exc:
        return SourceCheck(allowed=False, reason=f"cannot resolve path: {exc}")
    if allowlist:
        roots = [Path(a).expanduser().resolve() for a in allowlist if "://" not in a]
        if not any(rp == r or r in rp.parents for r in roots):
            return SourceCheck(allowed=False, reason=f"path '{s}' is outside the allowed directories")
    return SourceCheck(allowed=True, reason="ok", normalized=str(rp))
