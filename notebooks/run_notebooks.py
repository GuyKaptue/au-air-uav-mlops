"""Execute every notebook with nbclient and write docs/reports/notebook_execution.md.

A notebook failure is recorded with its error; failures are never hidden. Exit code 1 if any notebook failed.
The report now also records each notebook's cell count and artifact directory (outputs/<topic>/), so the
execution record doubles as an artifact inventory.
"""

import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

HERE = Path(__file__).parent
ROOT = HERE.parent

# Notebook topic -> artifact subdirectory under outputs/ (matches _common.save_json / save_fig usage).
ARTIFACT_DIRS = {
    "01_dataset_exploration": "dataset_exploration",
    "02_annotation_and_telemetry_analysis": "annotation_and_telemetry",
    "03_data_preprocessing_and_splits": "preprocessing_and_splits",
    "04_image_augmentation_and_simulation": "augmentation_and_simulation",
    "05_model_architecture_and_training": "model_architecture_and_training",
    "06_training_evaluation_and_error_analysis": "training_evaluation",
    "07_mlflow_experiment_tracking": "mlflow_tracking",
    "08_onnx_export_and_parity": "onnx_export",
    "09_int8_quantization": "int8_quantization",
    "10_edge_inference_benchmarking": "edge_benchmarking",
    "11_simulation_robustness_evaluation": "robustness_evaluation",
    "12_model_promotion_and_registry": "model_promotion",
    "13_inference_service_and_deployment": "inference_service",
}


def _artifact_dirs(path: Path) -> str:
    """Return the artifact subdirectories under outputs/ that this notebook produced."""
    topic = path.stem
    sub = ARTIFACT_DIRS.get(topic, "")
    if not sub:
        return "-"
    base = ROOT / "outputs" / sub
    if not base.is_dir():
        return "(none)"
    dirs = sorted({p.parent.name or p.name for p in base.rglob("*") if p.is_dir()})
    return ", ".join(dirs) if dirs else "(empty)"


def main() -> int:
    rows, failed = [], 0
    for path in sorted(HERE.glob("[0-9][0-9]_*.ipynb")):
        nb = nbformat.read(path, as_version=4)
        t0 = time.time()
        try:
            NotebookClient(
                nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": str(HERE)}}
            ).execute()
            status, err = "executed", ""
        except Exception as exc:  # noqa: BLE001 - recorded, not hidden
            status, err = "FAILED", f"{type(exc).__name__}: {str(exc).splitlines()[-1] if str(exc) else ''}"
            failed += 1
        nbformat.write(nb, path)
        mode = (
            "REAL"
            if any("DATA MODE: REAL" in str(o.get("text", "")) for c in nb.cells for o in c.get("outputs", []))
            else "SYNTHETIC"
        )
        rows.append(
            (
                path.name,
                status,
                mode,
                f"{time.time() - t0:.0f}s",
                str(len(nb.cells)),
                _artifact_dirs(path),
                err,
            )
        )
        print(rows[-1], flush=True)
    out = ROOT / "docs" / "reports" / "notebook_execution.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Notebook execution",
        "",
        "| Notebook | Status | Data mode | Time | Cells | Artifact dirs | Error |",
        "|---|---|---|---|---|---|---|",
    ]
    lines += [f"| {a} | {b} | {c} | {d} | {e} | {f} | {g} |" for a, b, c, d, e, f, g in rows]
    lines += ["", "SYNTHETIC rows validate notebook machinery only; they are not AU-AIR results."]
    out.write_text("\n".join(lines) + "\n")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
