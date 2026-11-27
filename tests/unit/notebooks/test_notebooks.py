"""Static checks on the 13 notebooks. Execution is done by notebooks/run_notebooks.py (see docs/reports).

Section 9.4 automated checks: 13 notebooks exist and are numbered, data-mode banner first, all cells executed
without errors, mode labelling present in outputs, each notebook records execution metadata (environment_cell),
references ws.mode_label, and saves artifacts under the expected outputs/<topic>/ directory.
"""

import re

import nbformat

from uav_mlops.utils.paths import repo_root

NB_DIR = repo_root() / "notebooks"

EXPECTED_TOPICS = {
    "01_dataset_exploration": "dataset_exploration",
    "02_annotation_and_telemetry_analysis": "annotation_telemetry",
    "03_data_preprocessing_and_splits": "preprocessing_splits",
    "04_image_augmentation_and_simulation": "augmentation_simulation",
    "05_model_architecture_and_training": "model_training",
    "06_training_evaluation_and_error_analysis": "evaluation_error_analysis",
    "07_mlflow_experiment_tracking": "mlflow_tracking",
    "08_onnx_export_and_parity": "onnx_parity",
    "09_int8_quantization": "quantization",
    "10_edge_inference_benchmarking": "edge_benchmarking",
    "11_simulation_robustness_evaluation": "robustness_evaluation",
    "12_model_promotion_and_registry": "promotion_registry",
    "13_inference_service_and_deployment": "inference_service",
}


def _paths():
    return sorted(NB_DIR.glob("[0-9][0-9]_*.ipynb"))


def _source(cell):
    return "".join(cell.source if isinstance(cell.source, str) else cell.source)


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


# ---------------------------------------------------------------------------
# Section 9.4 automated checks
# ---------------------------------------------------------------------------

def test_every_notebook_records_execution_metadata():
    """Each notebook must call C.environment_cell (produces the REC provenance block)."""
    for p in _paths():
        nb = nbformat.read(p, as_version=4)
        src = "\n".join(_source(c) for c in nb.cells if c.cell_type == "code")
        assert "environment_cell" in src, f"{p.name}: missing execution metadata cell"


def test_data_mode_label_referenced():
    """Notebooks that create figures must reference ws.mode_label so titles carry the execution mode."""
    for p in _paths():
        nb = nbformat.read(p, as_version=4)
        src = "\n".join(_source(c) for c in nb.cells if c.cell_type == "code")
        if "plt." in src:
            assert "mode_label" in src, f"{p.name}: creates figures but no data-mode label reference"


def _call_args(src, start):
    """Extract the argument string of a call whose opening paren is at ``start``."""
    depth = 1
    i = start
    while i < len(src) and depth:
        if src[i] == "(":
            depth += 1
        elif src[i] == ")":
            depth -= 1
        i += 1
    return src[start:i - 1]


def _split_top_level(args):
    parts, cur, d = [], "", 0
    for ch in args:
        if ch in "([{":
            d += 1
            cur += ch
        elif ch in ")]}":
            d -= 1
            cur += ch
        elif ch == "," and d == 0:
            parts.append(cur.strip())
            cur = ""
        else:
            cur += ch
    if cur.strip():
        parts.append(cur.strip())
    return parts


def _subdir_value(arg):
    """Return the string value of a `subdir="..."` kwarg, or None."""
    arg = arg.strip()
    m = re.fullmatch(r'subdir\s*=\s*"([^"]*)"', arg) or re.fullmatch(r"subdir\s*=\s*'([^']*)'", arg)
    return m.group(1) if m else None


def test_artifact_subdirs_match_expected_topic():
    """ws.save_json(...) / ws.artifact_dir(...) subdir args must match the notebook's topic directory."""
    for p in _paths():
        topic = p.stem
        expected = EXPECTED_TOPICS[topic]
        nb = nbformat.read(p, as_version=4)
        for c in nb.cells:
            if c.cell_type != "code":
                continue
            src = _source(c)
            for call in ("save_json", "artifact_dir"):
                for m in re.finditer(r"\b" + re.escape(call) + r"\s*\(", src):
                    args = _call_args(src, m.end())
                    parts = _split_top_level(args)
                    # subdir is the 3rd positional arg of save_json, 1st of artifact_dir
                    subdir_index = 2 if call == "save_json" else 0
                    subdir = None
                    if len(parts) > subdir_index:
                        subdir = _subdir_value(parts[subdir_index])
                    if subdir and subdir not in (expected, ""):
                        raise AssertionError(
                            f"{p.name}: {call} subdir {subdir!r} != expected topic dir {expected!r}"
                        )
