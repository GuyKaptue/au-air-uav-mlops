"""Repository path resolution.

All relative paths in configuration files are resolved against the repository root so that the CLI, tests and
notebooks behave identically regardless of the current working directory.
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT_ENV_VAR = "UAV_MLOPS_ROOT"
_MARKER = "pyproject.toml"


class RepositoryRootError(RuntimeError):
    """Raised when the repository root cannot be located."""


def _is_root(path: Path) -> bool:
    marker = path / _MARKER
    if not marker.is_file():
        return False
    try:
        return 'name = "au-air-uav-mlops"' in marker.read_text(encoding="utf-8")
    except OSError:
        return False


def repo_root(start: Path | None = None) -> Path:
    """Return the repository root.

    Resolution order: the ``UAV_MLOPS_ROOT`` environment variable, then an upward search from ``start`` (default:
    current working directory), then an upward search from this file.
    """
    env = os.environ.get(ROOT_ENV_VAR)
    if env:
        root = Path(env).resolve()
        if not root.is_dir():
            raise RepositoryRootError(f"{ROOT_ENV_VAR} points to a missing directory: {root}")
        return root

    for origin in (start or Path.cwd(), Path(__file__)):
        for candidate in (origin.resolve(), *origin.resolve().parents):
            if _is_root(candidate):
                return candidate
    raise RepositoryRootError(
        f"Could not locate the repository root (no {_MARKER} naming au-air-uav-mlops). "
        f"Set {ROOT_ENV_VAR} or run from inside the repository."
    )


def resolve_path(path: str | Path, root: Path | None = None) -> Path:
    """Resolve ``path`` against ``root`` (default: repository root) unless it is already absolute."""
    p = Path(path).expanduser()
    if p.is_absolute():
        return p
    return (root or repo_root()) / p
