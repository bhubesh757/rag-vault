"""Minimal JSON-over-HTTP client (urllib) with retry, backoff and Retry-After support.

Used by the OpenAI / Azure OpenAI / Anthropic providers so no vendor SDK is needed.
Retries on 408, 409, 429, 5xx and network errors; never logs request bodies or keys.
"""
from __future__ import annotations

import json
import random
import socket
import time
import urllib.error
import urllib.request
from typing import Any, Iterator

from .errors import ProviderError
from .log import get_logger

log = get_logger("http")
RETRY_STATUS = {408, 409, 429, 500, 502, 503, 504, 529}


def _check_url(url: str) -> None:
    if not url.startswith(("https://", "http://")):
        raise ProviderError(f"refusing non-HTTP URL: {url[:40]}")


def post_json(url: str, payload: dict[str, Any], headers: dict[str, str], *, timeout: float = 60,
              attempts: int = 4, backoff: float = 1.0, max_backoff: float = 30.0) -> dict[str, Any]:
    """POST JSON and return the decoded JSON response, retrying transient failures."""
    _check_url(url)
    body = json.dumps(payload).encode("utf-8")
    hdrs = {"Content-Type": "application/json", "User-Agent": "ragkit/1.0", **headers}
    last: str = ""
    for i in range(max(1, attempts)):
        req = urllib.request.Request(url, data=body, headers=hdrs, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - scheme checked
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:500]
            last = f"HTTP {exc.code}: {detail}"
            if exc.code not in RETRY_STATUS or i + 1 >= attempts:
                raise ProviderError(f"{url.split('?')[0]} -> {last}") from exc
            delay = _retry_after(exc) or min(max_backoff, backoff * 2 ** i) * (0.5 + random.random() / 2)
        except (urllib.error.URLError, socket.timeout, TimeoutError, ConnectionError) as exc:
            last = f"network error: {exc}"
            if i + 1 >= attempts:
                raise ProviderError(f"{url.split('?')[0]} -> {last}") from exc
            delay = min(max_backoff, backoff * 2 ** i) * (0.5 + random.random() / 2)
        log.warning("request to %s failed (%s); retry %d/%d in %.1fs", url.split("?")[0], last[:80], i + 1,
                    attempts - 1, delay)
        time.sleep(delay)
    raise ProviderError(last)


def _retry_after(exc: urllib.error.HTTPError) -> float | None:
    val = exc.headers.get("Retry-After") if exc.headers else None
    try:
        return min(60.0, float(val)) if val else None
    except ValueError:
        return None


def stream_sse(url: str, payload: dict[str, Any], headers: dict[str, str], *, timeout: float = 120) -> Iterator[dict[str, Any]]:
    """POST and yield decoded JSON objects from a server-sent-events response (no retry mid-stream)."""
    _check_url(url)
    body = json.dumps(payload).encode("utf-8")
    hdrs = {"Content-Type": "application/json", "Accept": "text/event-stream", "User-Agent": "ragkit/1.0", **headers}
    req = urllib.request.Request(url, data=body, headers=hdrs, method="POST")
    try:
        resp = urllib.request.urlopen(req, timeout=timeout)  # noqa: S310
    except urllib.error.HTTPError as exc:
        raise ProviderError(f"HTTP {exc.code}: {exc.read().decode('utf-8', errors='replace')[:500]}") from exc
    except urllib.error.URLError as exc:
        raise ProviderError(f"network error: {exc}") from exc
    with resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                return
            try:
                yield json.loads(data)
            except json.JSONDecodeError:
                continue
