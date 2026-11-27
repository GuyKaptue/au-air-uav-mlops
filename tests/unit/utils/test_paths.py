from pathlib import Path

import pytest

from uav_mlops.utils.paths import ROOT_ENV_VAR, RepositoryRootError, repo_root, resolve_path


def test_repo_root_found_from_package():
    root = repo_root()
    assert (root / "pyproject.toml").is_file()


def test_env_override(tmp_path, monkeypatch):
    monkeypatch.setenv(ROOT_ENV_VAR, str(tmp_path))
    assert repo_root() == tmp_path.resolve()


def test_env_override_missing_dir(tmp_path, monkeypatch):
    monkeypatch.setenv(ROOT_ENV_VAR, str(tmp_path / "missing"))
    with pytest.raises(RepositoryRootError):
        repo_root()


def test_resolve_path_relative_and_absolute(tmp_path):
    assert resolve_path("a/b", root=tmp_path) == tmp_path / "a" / "b"
    absolute = Path(tmp_path / "x").resolve()
    assert resolve_path(absolute, root=Path("/nonexistent")) == absolute
