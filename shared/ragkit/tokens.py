"""Token counting: tiktoken when installed and the encoding loads, else a regex estimate.

Set ``RAGKIT_TOKENIZER=estimate`` to skip tiktoken (e.g. offline, where the
encoding file cannot be downloaded). ``RAGKIT_OFFLINE=1`` and ``MOCK_LLM=1``
(set by every CLI's ``--mock``) also skip it unless the encoding is already in
tiktoken's local cache, so mock runs never touch the network. Loading the encoding is bounded by
``RAGKIT_TIKTOKEN_TIMEOUT`` seconds (default 3); after one failure the estimate is used.

``count_tokens`` never raises; the estimate is within ~10-15% of cl100k for English.
"""
from __future__ import annotations

import os
import re
from functools import lru_cache
from typing import Any

_WORD = re.compile(r"\w+|[^\w\s]", re.UNICODE)


_LOAD_FAILED = False


def _load_with_timeout(fn: Any, arg: str, timeout: float) -> tuple[Any | None, BaseException | None]:
    """Run ``fn(arg)`` in a daemon thread; returns (encoding or None, error or None; TimeoutError on timeout).

    tiktoken downloads encodings with ``requests.get`` and no timeout, so an
    offline or firewalled machine could otherwise hang on the first count.
    """
    import threading

    box: dict[str, Any] = {}

    def run() -> None:
        try:
            box["enc"] = fn(arg)
        except BaseException as exc:  # noqa: BLE001 - any failure means "use the estimate"
            box["err"] = exc

    t = threading.Thread(target=run, name="ragkit-tiktoken-load", daemon=True)
    t.start()
    t.join(timeout)
    if t.is_alive():
        return None, TimeoutError(f"tiktoken load exceeded {timeout}s")
    return box.get("enc"), box.get("err")


def _offline() -> bool:
    """True when the environment asks for no network (offline or mock runs)."""
    return (os.environ.get("RAGKIT_OFFLINE", "").lower() in ("1", "true", "yes")
            or os.environ.get("MOCK_LLM", "").lower() in ("1", "true", "yes"))


_BLOB = "https://openaipublic.blob.core.windows.net/encodings/{}.tiktoken"


def _in_local_cache(tiktoken: Any, model: str) -> bool:
    """True when tiktoken can load ``model``'s encoding from its local cache (no download)."""
    import hashlib
    import tempfile

    try:
        name = model if model in tiktoken.list_encoding_names() else tiktoken.encoding_name_for_model(model)
    except Exception:  # noqa: BLE001 - unknown model: treat as not cached
        return False
    if name == "p50k_edit":
        name = "p50k_base"
    if name not in ("cl100k_base", "o200k_base", "p50k_base", "r50k_base"):
        return False
    cache_dir = os.environ.get("TIKTOKEN_CACHE_DIR", os.environ.get(
        "DATA_GYM_CACHE_DIR", os.path.join(tempfile.gettempdir(), "data-gym-cache")))
    if not cache_dir:
        return False
    key = hashlib.sha1(_BLOB.format(name).encode()).hexdigest()
    return os.path.isfile(os.path.join(cache_dir, key))


@lru_cache(maxsize=8)
def _encoding(model: str) -> Any | None:
    global _LOAD_FAILED
    if os.environ.get("RAGKIT_TOKENIZER", "").lower() == "estimate" or _LOAD_FAILED:
        return None
    try:
        import tiktoken  # optional
    except ImportError:
        return None
    if _offline() and not _in_local_cache(tiktoken, model):
        return None  # offline/mock: never download an encoding
    timeout = float(os.environ.get("RAGKIT_TIKTOKEN_TIMEOUT", "3") or 3)

    def load(name: str) -> Any:
        try:
            return tiktoken.get_encoding(name)
        except ValueError:
            return tiktoken.encoding_for_model(name)

    enc, err = _load_with_timeout(load, model, timeout)
    if enc is None and not isinstance(err, (KeyError, ValueError)):
        _LOAD_FAILED = True  # network/timeout: do not retry the download for every other model name
    return enc


def estimate_tokens(text: str) -> int:
    """Regex estimate: words count ~1.3 tokens when long, punctuation 1."""
    n = 0
    for tok in _WORD.findall(text):
        n += 1 if len(tok) <= 4 else 1 + (len(tok) - 1) // 5
    return n


def count_tokens(text: str, model: str = "cl100k_base") -> int:
    """Count tokens in ``text`` for ``model`` (an encoding or model name)."""
    if not text:
        return 0
    enc = _encoding(model)
    if enc is not None:
        try:
            return len(enc.encode(text, disallowed_special=()))
        except Exception:  # noqa: BLE001
            pass
    return estimate_tokens(text)


def tokenize(text: str, model: str = "cl100k_base") -> tuple[list[Any], bool]:
    """Return (tokens, exact). Exact tokens are ints from tiktoken; estimates are word strings."""
    enc = _encoding(model)
    if enc is not None:
        try:
            return enc.encode(text, disallowed_special=()), True
        except Exception:  # noqa: BLE001
            pass
    return _WORD.findall(text), False


def detokenize(tokens: list[Any], model: str = "cl100k_base") -> str:
    """Inverse of :func:`tokenize` for exact tokens."""
    enc = _encoding(model)
    if enc is not None and tokens and isinstance(tokens[0], int):
        return enc.decode(tokens)
    return " ".join(map(str, tokens))


def backend(model: str = "cl100k_base") -> str:
    """'tiktoken' or 'estimate' — which counter is active."""
    return "tiktoken" if _encoding(model) is not None else "estimate"
