"""Make `import ragkit` work from the repo, an installed skill, or a pip install.

Copied as scripts/_bootstrap.py into every rag-vault skill. Search order:
an installed ragkit package, the copy the installer vendors into
scripts/vendor/, $RAG_VAULT_HOME/shared, then shared/ in any parent folder.
"""
import os
import sys
from pathlib import Path


def _setup() -> None:
    here = Path(__file__).resolve().parent
    candidates = [here / "vendor"]
    if os.environ.get("RAG_VAULT_HOME"):
        candidates.append(Path(os.environ["RAG_VAULT_HOME"]).expanduser() / "shared")
    candidates += [p / "shared" for p in here.parents]
    for c in candidates:
        if (c / "ragkit" / "__init__.py").exists():
            if str(c) not in sys.path:
                sys.path.insert(0, str(c))
            return
    try:
        import ragkit  # noqa: F401  (pip install -e shared/)
    except ImportError:
        sys.exit("ragkit not found. Run from the rag-vault repository, install the skill with "
                 "install_skills.py, set RAG_VAULT_HOME, or run: pip install -e shared/")


_setup()
