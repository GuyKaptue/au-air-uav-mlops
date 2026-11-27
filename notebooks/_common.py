"""Shared notebook workspace: data-mode detection, environment fingerprint, artifact helpers.

Every notebook starts with the same three lines::

    import _common as C
    ws = C.setup()
    C.show_banner(ws)

``setup()`` never guesses about the data. It reads the processed-dataset manifest and takes the data provenance
from it, so a notebook either states "REAL — AU-AIR DATA" or "SYNTHETIC — SOFTWARE VALIDATION ONLY", and a missing
prerequisite fails loudly instead of silently falling back to synthetic numbers.

Artifact layout and configuration loading are **not** re-implemented here: they come from
``uav_mlops.pipeline`` (``Layout``, ``load_configs``, ``read_json``, ``write_json``) so the notebooks, the CLI and
the CI jobs always agree on where a file lives.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

# Notebooks live in ``notebooks/`` and are executed with the repository root on ``sys.path`` by
# ``run_notebooks.py``; the explicit insert keeps a manual "Run All" from the notebooks directory working too.
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from uav_mlops.data.processed import load_dataset_manifest  # noqa: E402
from uav_mlops.pipeline import (  # noqa: E402
    NOT_MEASURED,
    Layout,
    load_configs,
    read_json,
    write_json,
)
from uav_mlops.utils.paths import repo_root, resolve_path  # noqa: E402
from uav_mlops.utils.reproducibility import environment_info, seed_everything  # noqa: E402

SEED = 42
"""Single seed for every notebook. Defined once here so no cell can drift from it."""

REAL_LABEL = "REAL — AU-AIR DATA"
SYNTHETIC_LABEL = "SYNTHETIC — SOFTWARE VALIDATION ONLY"

__all__ = [
    "NOT_MEASURED",
    "SEED",
    "Workspace",
    "environment_cell",
    "save_fig",
    "setup",
    "show_banner",
]


class Workspace:
    """Resolved paths, configurations and provenance for one notebook execution."""

    def __init__(self, mode: str, provenance: str, created_at: float) -> None:
        if mode not in ("REAL", "SYNTHETIC"):
            raise ValueError(f"mode must be REAL or SYNTHETIC, got {mode!r}")
        self.mode = mode
        self.data_provenance = provenance
        self.created_at = created_at
        self.root = repo_root()
        self.layout = Layout(self.root)
        self.cfgs: dict[str, dict[str, Any]] = load_configs()
        paths = self.cfgs["dataset"]["dataset"]["paths"]
        self.processed: Path = resolve_path(paths["processed_dir"], self.root)
        self.raw_annotations: Path = resolve_path(paths["annotations_file"], self.root)
        self.manifest: dict[str, Any] = load_dataset_manifest(self.processed)

    @property
    def mode_label(self) -> str:
        """Short, unambiguous label used in every figure title."""
        return REAL_LABEL if self.mode == "REAL" else SYNTHETIC_LABEL

    @property
    def scientifically_interpretable(self) -> bool:
        """True only for real AU-AIR data: synthetic numbers say nothing about AU-AIR performance."""
        return self.mode == "REAL"

    @property
    def banner(self) -> str:
        if self.mode == "REAL":
            return "DATA MODE: REAL — AU-AIR DATA (data/processed). Missing results are shown as NOT MEASURED."
        return (
            "DATA MODE: SYNTHETIC — drawn shapes, NOT AU-AIR. "
            "Numbers below validate the machinery only and say nothing about AU-AIR performance."
        )

    def artifact_dir(self, subdir: str) -> Path:
        """Resolve and create ``outputs/<subdir>/``, returning the directory path.

        Used so every notebook writes its figures and JSON under ``outputs/<topic>/`` and never
        into dataset directories.
        """
        target = self.layout.root / "outputs" / subdir
        target.mkdir(parents=True, exist_ok=True)
        print(f"artifact dir: {target.relative_to(self.root)}")
        return target

    def save_json(self, name: str, obj: Any, subdir: str = "") -> Path:
        """Write ``outputs/<subdir>/<name>`` atomically and print where it went."""
        if not name.endswith(".json"):
            raise ValueError(f"artifact name must end with .json, got {name!r}")
        target = self.layout.root / "outputs" / subdir / name if subdir else self.layout.root / "outputs" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        path = write_json(target, obj)
        print(f"artifact written: {path.relative_to(self.root)}")
        return path

    def require_mode(self, mode: str) -> None:
        """Assert the notebook is running in the given mode, else raise with an actionable message."""
        if self.mode != mode:
            raise RuntimeError(
                f"this cell requires DATA MODE: {mode} but the notebook is in {self.mode} mode. "
                "Run with the matching data available (see docs/operations/dataset_placement.md)."
            )

    def metric_file(self, name: str) -> dict[str, Any] | None:
        """Parsed ``outputs/metrics/<name>``, or ``None`` when the pipeline has not produced it yet."""
        path = self.layout.metrics / name
        return read_json(path) if path.is_file() else None


def setup(seed: int = SEED) -> Workspace:
    """Seed the kernel, resolve the workspace and read the data provenance from the manifest.

    Raises ``RuntimeError`` with an actionable message when the processed dataset is missing: a notebook must not
    run on an absent prerequisite.
    """
    started = time.time()
    seed_everything(seed)
    paths = load_configs()["dataset"]["dataset"]["paths"]
    processed = resolve_path(paths["processed_dir"])
    if not (processed / "dataset_manifest.json").is_file():
        raise RuntimeError(
            f"no processed dataset at {processed} — run `make dataset-prepare` "
            "(or `make synthetic-pipeline` for a clearly labelled SYNTHETIC run) first; "
            "see docs/operations/dataset_placement.md"
        )
    provenance = str(load_dataset_manifest(processed)["data_provenance"])
    mode = "REAL" if provenance == "real" else "SYNTHETIC"
    return Workspace(mode=mode, provenance=provenance, created_at=started)


def show_banner(ws: Workspace) -> None:
    """Print the data-mode banner that labels every output of the notebook."""
    line = "=" * 100
    print(f"{line}\n{ws.banner}\n{line}")


def environment_cell(ws: Workspace, name: str) -> dict[str, Any]:
    """Record and print the reproducibility metadata returned for embedding in artifacts.

    The returned dictionary is the ``provenance`` block of every notebook artifact: notebook name, data mode,
    seed, environment fingerprint, dataset counts and content fingerprint.
    """
    rec = {
        "notebook": name,
        "mode": ws.mode,
        "mode_label": ws.mode_label,
        "seed": SEED,
        "processed_dir": str(ws.processed),
        "data_provenance_field": ws.data_provenance,
        "elapsed_s": round(time.time() - ws.created_at, 1),
        "environment": environment_info(),
        "scientifically_interpretable": ws.scientifically_interpretable,
        "dataset_counts": ws.manifest["counts"],
        "content_fingerprint": ws.manifest["content_fingerprint"],
    }
    packages = {k: v for k, v in rec["environment"]["packages"].items() if v}
    print(f"notebook : {name}")
    print(f"data mode: {rec['mode_label']} (manifest data_provenance={ws.data_provenance!r})")
    print(f"seed     : {SEED}")
    print(f"counts   : {rec['dataset_counts']} | fingerprint: {rec['content_fingerprint'][:16]}...")
    print(
        f"python   : {rec['environment']['python']} ({rec['environment']['implementation']}) "
        f"on {rec['environment']['platform']}"
    )
    print(f"packages : {', '.join(f'{k}={v}' for k, v in sorted(packages.items()))}")
    if not ws.scientifically_interpretable:
        print("WARNING  : SYNTHETIC data — these results are NOT AU-AIR measurements.")
    return rec


def save_fig(fig, name: str, dpi: int = 150) -> Path:
    """Save a matplotlib figure to ``outputs/figures/<name>`` and print the path."""
    if not name.endswith(".png"):
        raise ValueError(f"figure name must end with .png, got {name!r}")
    target = repo_root() / "outputs" / "figures" / name
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=dpi, bbox_inches="tight")
    print(f"figure written: {target.relative_to(repo_root())}")
    return target
