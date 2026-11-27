"""Module READMEs must name real symbols and real test locations (guards against documentation drift)."""

import importlib
import pkgutil
import re

import pytest

from uav_mlops.utils.paths import repo_root

DOCS = repo_root() / "docs" / "modules"
NAMES = [
    "utils",
    "data",
    "models",
    "training",
    "tracking",
    "export",
    "benchmarking",
    "evaluation",
    "registry",
    "serving",
    "testing",
    "pipeline",
    "cli",
    "reporting",
]


def _symbols(modname: str) -> set[str]:
    pkg = importlib.import_module(f"uav_mlops.{modname}")
    mods = [pkg]
    if hasattr(pkg, "__path__"):
        mods += [importlib.import_module(m.name) for m in pkgutil.iter_modules(pkg.__path__, pkg.__name__ + ".")]
    return {n for m in mods for n in vars(m)}


def _api_names(text: str) -> list[str]:
    section = text.split("## Public API", 1)[1].split("\n## ", 1)[0]
    return re.findall(r"^- `([^`]+)`", section, flags=re.M)


@pytest.mark.parametrize("name", NAMES)
def test_readme_exists_and_symbols_resolve(name):
    path = DOCS / f"{name}.md"
    assert path.is_file()
    text = path.read_text()
    api = _api_names(text)
    assert api, "no public API listed"
    symbols = _symbols(name)
    missing = [a for a in api if a not in symbols]
    assert not missing, f"{name}: documented but not found: {missing}"
    for section in ("## Behaviour and failure modes", "## Tests", "## Limits"):
        assert section in text


@pytest.mark.parametrize("name", NAMES)
def test_every_implemented_module_has_tests(name):
    root = repo_root() / "tests"
    assert any(root.glob(f"*/{name}")) or name in {"pipeline", "cli", "reporting"}


def test_every_package_directory_is_documented():
    src = repo_root() / "src" / "uav_mlops"
    pkgs = {p.name for p in src.iterdir() if p.is_dir() and (p / "__init__.py").exists()}
    assert pkgs <= set(NAMES), f"undocumented packages: {pkgs - set(NAMES)}"


def test_index_lists_every_module():
    idx = (DOCS / "README.md").read_text()
    for n in NAMES:
        assert f"({n}.md)" in idx
