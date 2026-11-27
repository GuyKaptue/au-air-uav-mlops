"""Static checks on the 13 notebooks. Execution is done by notebooks/run_notebooks.py (see docs/reports)."""

import nbformat

from uav_mlops.utils.paths import repo_root

NB_DIR = repo_root() / "notebooks"


def _paths():
    return sorted(NB_DIR.glob("[0-9][0-9]_*.ipynb"))


def test_thirteen_notebooks_exist_and_are_numbered_contiguously():
    assert [p.name[:2] for p in _paths()] == [f"{i:02d}" for i in range(1, 14)]


def test_every_notebook_prints_data_mode_banner_first():
    for p in _paths():
        nb = nbformat.read(p, as_version=4)
        assert "show_banner" in nb.cells[1].source, p.name


def test_notebooks_were_executed_without_errors():
    for p in _paths():
        nb = nbformat.read(p, as_version=4)
        code = [c for c in nb.cells if c.cell_type == "code"]
        assert all(c.get("execution_count") for c in code), f"{p.name} not executed"
        for c in code:
            assert not any(o.output_type == "error" for o in c.outputs), p.name


def test_synthetic_runs_are_labelled_in_outputs():
    for p in _paths():
        nb = nbformat.read(p, as_version=4)
        text = "".join(str(o.get("text", "")) for c in nb.cells for o in c.get("outputs", []))
        assert "DATA MODE: REAL" in text or "SYNTHETIC" in text, p.name
