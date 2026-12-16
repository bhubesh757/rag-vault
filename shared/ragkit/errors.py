"""Exception hierarchy for ragkit.

Every error raised on purpose by ragkit derives from :class:`RagkitError`, so
callers can catch one base class. CLIs map them to exit codes:
``MissingDependency`` -> 3, ``ConfigError``/``IngestionError`` -> 2.
"""
from __future__ import annotations


class RagkitError(Exception):
    """Base class for all ragkit errors."""


class MissingDependency(RagkitError):
    """An optional package needed for the requested feature is not installed."""

    def __init__(self, package: str, pip_name: str | None = None, feature: str = "") -> None:
        self.package = package
        self.pip_name = pip_name or package
        self.feature = feature
        what = f" for {feature}" if feature else ""
        super().__init__(f"Missing optional dependency '{package}'{what}. "
                         f"Install it with: pip install {self.pip_name}")


class ConfigError(RagkitError):
    """Invalid configuration, arguments or environment."""


class IngestionError(RagkitError):
    """A document could not be loaded, parsed or validated."""


class StoreError(RagkitError):
    """A vector store or graph store operation failed."""


class ProviderError(RagkitError):
    """A remote model provider returned an error after all retries."""


class SecurityError(RagkitError):
    """A security policy blocked the operation (source not allowed, injection, auth)."""
