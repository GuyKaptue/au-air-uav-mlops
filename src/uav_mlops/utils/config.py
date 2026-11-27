"""YAML configuration loading, validation helpers, overrides and hashing."""

from __future__ import annotations

import copy
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import yaml

from uav_mlops.utils.paths import repo_root

_SCI_FLOAT = re.compile(r"[+-]?(\d+\.?\d*|\.\d+)[eE][+-]?\d+")


class ConfigError(ValueError):
    """Raised for missing, malformed or inconsistent configuration."""


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML mapping from ``path``."""
    p = Path(path)
    if not p.is_file():
        raise ConfigError(f"Configuration file not found: {p}")
    try:
        data = yaml.safe_load(p.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML in {p}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"Top level of {p} must be a mapping, got {type(data).__name__}")
    return data


def load_named(name: str, config_dir: Path | None = None) -> dict[str, Any]:
    """Load ``configs/<name>.yaml`` from the repository (or ``config_dir``)."""
    directory = config_dir or (repo_root() / "configs")
    return load_yaml(directory / f"{name}.yaml")


def require_keys(cfg: dict[str, Any], keys: list[str], where: str) -> None:
    """Raise :class:`ConfigError` listing every missing key in ``cfg``."""
    missing = [k for k in keys if k not in cfg]
    if missing:
        raise ConfigError(f"{where}: missing required keys {missing}")


def get_path(cfg: dict[str, Any], dotted: str, default: Any = ...) -> Any:
    """Fetch ``a.b.c`` from a nested mapping; raise if absent and no default is given."""
    node: Any = cfg
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            if default is ...:
                raise ConfigError(f"Missing configuration key: {dotted}")
            return default
        node = node[part]
    return node


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Return a new mapping where ``override`` is recursively merged into ``base``."""
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _parse_scalar(raw: str) -> Any:
    """Parse an override value as YAML, additionally accepting YAML-1.2 style floats such as ``1e-3``.

    PyYAML implements YAML 1.1, which reads ``1e-3`` as the *string* '1e-3' (it requires ``1.0e-3``). Passing that
    string to an optimizer would fail late or silently, so numeric-looking strings are converted here.
    """
    value = yaml.safe_load(raw)
    if isinstance(value, str) and _SCI_FLOAT.fullmatch(value.strip()):
        return float(value)
    return value


def apply_overrides(cfg: dict[str, Any], overrides: list[str]) -> dict[str, Any]:
    """Apply ``key.sub=value`` overrides; values are parsed as YAML scalars (``3``, ``true``, ``[1,2]``, ``1e-3``)."""
    out = copy.deepcopy(cfg)
    for item in overrides:
        if "=" not in item:
            raise ConfigError(f"Override must look like key=value, got: {item!r}")
        key, raw = item.split("=", 1)
        try:
            value = _parse_scalar(raw)
        except yaml.YAMLError as exc:
            raise ConfigError(f"Cannot parse override value in {item!r}: {exc}") from exc
        node = out
        parts = key.split(".")
        for part in parts[:-1]:
            nxt = node.get(part)
            if not isinstance(nxt, dict):
                raise ConfigError(f"Override path {key!r}: {part!r} is not a mapping in the configuration")
            node = nxt
        if parts[-1] not in node:
            raise ConfigError(f"Override refers to unknown key: {key!r}")
        node[parts[-1]] = value
    return out


def config_hash(cfg: dict[str, Any]) -> str:
    """SHA-256 of the canonical JSON form of ``cfg`` (key order independent)."""
    canonical = json.dumps(cfg, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
