"""Stage orchestration shared by the CLI, notebooks and CI. Every stage reads/writes well-known files under
``out_root`` so stages can be run independently, and every result JSON carries the data provenance."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from uav_mlops.benchmarking.latency import benchmark_model
from uav_mlops.benchmarking.memory import measure_rss_mb
from uav_mlops.data.checksum import atomic_write_text, sha256_file
from uav_mlops.data.download import verify_raw_layout
from uav_mlops.data.prepare_auair import audit_annotations, prepare_dataset
from uav_mlops.data.preprocess import to_model_input
from uav_mlops.data.processed import load_dataset_manifest, load_split, verify_processed
from uav_mlops.evaluation.evaluator import evaluate_session
from uav_mlops.evaluation.robustness import evaluate_conditions
from uav_mlops.evaluation.sim_gate import evaluate_gates, flatten_metrics
from uav_mlops.export.export_onnx import export_to_onnx, load_model_from_checkpoint
from uav_mlops.export.parity import check_parity, make_session, parity_inputs
from uav_mlops.export.quantize_onnx import quantize_dynamic_uint8, quantize_static_qdq
from uav_mlops.registry.model_registry import ModelRegistry
from uav_mlops.serving.inference import write_model_meta
from uav_mlops.utils.config import apply_overrides, load_named
from uav_mlops.utils.logging import get_logger
from uav_mlops.utils.paths import repo_root, resolve_path

log = get_logger("pipeline")

NOT_MEASURED = "NOT MEASURED"


class StageError(RuntimeError):
    """A pipeline stage cannot run because a prerequisite artifact is missing or a check failed."""


def write_json(path: str | Path, obj: Any) -> Path:
    p = Path(path)
    atomic_write_text(p, json.dumps(obj, indent=2, sort_keys=True, default=str) + "\n")
    return p


def read_json(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.is_file():
        raise StageError(f"Required artifact missing: {p}")
    return json.loads(p.read_text(encoding="utf-8"))


class Layout:
    """Where every artifact lives, relative to ``out_root`` (default: repository root)."""

    def __init__(self, out_root: str | Path | None = None, run_name: str = "baseline") -> None:
        self.root = Path(out_root).resolve() if out_root else repo_root()
        self.run_name = run_name
        o = self.root / "outputs"
        self.checkpoints = o / "checkpoints" / run_name
        self.onnx = o / "onnx"
        self.metrics = o / "metrics"
        self.benchmarks = o / "benchmarks"
        self.reports = o / "reports"
        self.figures = o / "figures"
        self.registry = o / "registry"
        self.mlflow = o / "mlflow"
        self.fp32 = self.onnx / "model_fp32.onnx"
        self.int8 = self.onnx / "model_int8_static.onnx"
        self.int8_dynamic = self.onnx / "model_int8_dynamic.onnx"
        self.best_ckpt = self.checkpoints / "best.pt"


def load_configs(overrides: list[str] | None = None) -> dict[str, dict[str, Any]]:
    """Load all configs; ``section.key=value`` overrides are applied to the matching top-level section."""
    cfgs = {
        n: load_named(n)
        for n in ("dataset", "model", "train", "export", "quantization", "benchmark", "evaluation", "gates", "serving")
    }
    for item in overrides or []:
        top = item.split(".", 1)[0]
        for cfg in cfgs.values():
            if top in cfg:
                cfg.update(apply_overrides(cfg, [item]))
                break
        else:
            raise StageError(f"override {item!r} matches no configuration section")
    return cfgs


def _split(processed: Path, split: str):
    return load_split(processed, split)


def stage_dataset_audit(cfgs: dict, annotations: Path, images: Path, layout: Layout) -> dict[str, Any]:
    d = cfgs["dataset"]["dataset"]
    layout_rep = verify_raw_layout(annotations, images, d["expected_counts"]["frames"], tolerance_fraction=0.0)
    if not Path(annotations).is_file():
        out = {"status": "NOT VALIDATED", "reason": "annotation file not provided", "layout": layout_rep.to_dict()}
    else:
        out = {
            "status": "audited",
            "layout": layout_rep.to_dict(),
            "annotations": audit_annotations(d, Path(annotations)),
        }
    write_json(layout.metrics / "dataset_audit.json", out)
    return out


def stage_prepare(cfgs: dict, annotations: Path, images: Path, processed: Path, layout: Layout, hash_images=False):
    d = cfgs["dataset"]["dataset"]
    max_missing = float((d.get("prepare") or {}).get("max_missing_image_fraction", 0.0))
    res = prepare_dataset(
        d,
        annotations,
        images,
        processed,
        layout.root / "data" / "manifests",
        hash_images,
        max_missing_image_fraction=max_missing,
    )
    return {
        "counts": res.counts,
        "rejected": res.rejected,
        "provenance": res.provenance,
        "manifest": str(res.manifest_path),
    }


def stage_train(cfgs: dict, processed: Path, layout: Layout, resume: bool = False, mlflow_on: bool | None = None):
    from uav_mlops.tracking.mlflow_tracker import MlflowTracker, sqlite_uri
    from uav_mlops.training.train import run_training

    tcfg = cfgs["train"]["train"]
    tcfg["run_name"] = layout.run_name
    use_mlflow = tcfg["mlflow"]["enabled"] if mlflow_on is None else mlflow_on
    model_cfg = cfgs["model"]["model"]
    if use_mlflow:
        ml = tcfg["mlflow"]
        with MlflowTracker(
            sqlite_uri(layout.mlflow / "mlflow.db"), ml["experiment"], layout.mlflow / "artifacts", layout.run_name
        ) as tracker:
            return run_training(tcfg, model_cfg, processed, layout.checkpoints, tracker, resume)
    return run_training(tcfg, model_cfg, processed, layout.checkpoints, None, resume)


def stage_export(cfgs: dict, processed: Path, layout: Layout) -> dict[str, Any]:
    e = cfgs["export"]["export"]
    manifest = load_dataset_manifest(processed)
    model, state = load_model_from_checkpoint(layout.best_ckpt)
    size = int(state["model_config"]["input_size"])
    rec = export_to_onnx(
        model, layout.fp32, size, e["opset"], e["exporter"], e["dynamic_batch"], e["input_name"], e["output_name"]
    )
    val = _split(processed, "val")
    real = to_model_input(np.array(val.images[: min(64, len(val))]))
    p = e["parity"]
    parity = check_parity(
        model,
        layout.fp32,
        parity_inputs(real, int(p["n_random_inputs"]), size),
        float(p["atol"]),
        float(p["rtol"]),
        float(p["min_agreement"]),
    )
    write_model_meta(
        layout.fp32,
        manifest["class_names"],
        size,
        manifest["crop"]["resample"],
        manifest["data_provenance"],
        {"checkpoint_sha256": sha256_file(layout.best_ckpt), "dataset_fingerprint": manifest["content_fingerprint"]},
    )
    out = {"data_provenance": manifest["data_provenance"], "export": rec, "parity": parity}
    write_json(layout.metrics / "onnx_validation.json", out)
    return out


def stage_quantize(cfgs: dict, processed: Path, layout: Layout) -> dict[str, Any]:
    q = cfgs["quantization"]["quantization"]
    manifest = load_dataset_manifest(processed)
    size = int(manifest["crop"]["size"])
    cal = q["calibration"]
    train = _split(processed, cal["split"])
    rng = np.random.default_rng(int(cal["seed"]))
    idx = np.sort(rng.choice(len(train), size=min(int(cal["n_samples"]), len(train)), replace=False))
    calib_images = np.array(train.images[idx])
    static = quantize_static_qdq(
        layout.fp32,
        layout.int8,
        calib_images,
        cal["split"],
        "images",
        q["per_channel"],
        q["weight_type"],
        q["activation_type"],
        q["calibrate_method"],
    )
    dynamic = quantize_dynamic_uint8(layout.fp32, layout.int8_dynamic)
    test = _split(processed, "test")
    names = test.class_names
    acc = {}
    for label, path in (("fp32", layout.fp32), ("int8_static", layout.int8), ("int8_dynamic", layout.int8_dynamic)):
        m = evaluate_session(make_session(path), test.images, test.labels, names)
        acc[label] = {k: m[k] for k in ("accuracy", "macro_f1", "weighted_f1")} | {
            "per_class_f1": {c: v["f1"] for c, v in m["per_class"].items()}
        }
    fp_logits = _logits(layout.fp32, test.images)
    drift = {}
    for label, path in (("int8_static", layout.int8), ("int8_dynamic", layout.int8_dynamic)):
        q_logits = _logits(path, test.images)
        d = np.abs(fp_logits - q_logits)
        drift[label] = {
            "max_abs_logit_diff": float(d.max()),
            "mean_abs_logit_diff": float(d.mean()),
            "prediction_agreement_with_fp32": float((fp_logits.argmax(1) == q_logits.argmax(1)).mean()),
        }
    out = {
        "data_provenance": manifest["data_provenance"],
        "input_size": size,
        "evaluation_split": "test",
        "static": static,
        "dynamic": dynamic,
        "accuracy": acc,
        "numerical_drift_vs_fp32": drift,
        "per_class_f1_delta_static": {
            c: acc["int8_static"]["per_class_f1"][c] - acc["fp32"]["per_class_f1"][c] for c in names
        },
    }
    write_json(layout.metrics / "quantization.json", out)
    return out


def _logits(path: Path, images: np.ndarray) -> np.ndarray:
    from uav_mlops.evaluation.evaluator import predict_onnx

    return predict_onnx(make_session(path), images)


def stage_benchmark(cfgs: dict, processed: Path, layout: Layout) -> dict[str, Any]:
    b = cfgs["benchmark"]["benchmark"]
    manifest = load_dataset_manifest(processed)
    size = int(manifest["crop"]["size"])
    models = {"fp32": layout.fp32, "int8_static": layout.int8, "int8_dynamic": layout.int8_dynamic}
    out: dict[str, Any] = {"data_provenance": manifest["data_provenance"], "scope_note": b["scope_note"], "models": {}}
    for label, path in models.items():
        if not path.is_file():
            out["models"][label] = {"status": NOT_MEASURED, "reason": f"{path.name} not found"}
            continue
        res = benchmark_model(
            path,
            size,
            list(b["batch_sizes"]),
            int(b["warmup_iterations"]),
            int(b["measure_iterations"]),
            int(b["repeats"]),
            b["provider"],
            int(b["intra_op_threads"]),
        )
        res["size_mb"] = path.stat().st_size / (1024 * 1024)
        res["memory"] = measure_rss_mb(path, size, 1, int(b["memory_runs"]))
        out["models"][label] = res
    write_json(layout.benchmarks / "benchmark.json", out)
    return out


def stage_evaluate(cfgs: dict, processed: Path, layout: Layout, robustness: bool = False) -> dict[str, Any]:
    ev = cfgs["evaluation"]["evaluation"]
    manifest = load_dataset_manifest(processed)
    test = _split(processed, "test")
    out: dict[str, Any] = {"data_provenance": manifest["data_provenance"], "split": "test", "models": {}}
    for label, path in (("fp32", layout.fp32), ("int8_static", layout.int8)):
        if not path.is_file():
            out["models"][label] = {"status": NOT_MEASURED, "reason": f"{path.name} not found"}
            continue
        sess = make_session(path)
        if robustness:
            out["models"][label] = evaluate_conditions(
                sess,
                test.images,
                test.labels,
                test.class_names,
                ev["conditions"],
                int(ev["seed"]),
                int(ev["batch_size"]),
            )
        else:
            out["models"][label] = evaluate_session(
                sess, test.images, test.labels, test.class_names, batch_size=int(ev["batch_size"])
            )
    write_json(layout.metrics / ("robustness.json" if robustness else "evaluation_clear.json"), out)
    return out


def stage_gates(cfgs: dict, layout: Layout, register: bool = False) -> dict[str, Any]:
    """Evaluate gates for the FP32 candidate from stored results. Missing results -> missing metrics -> gate failure."""

    def maybe(p: Path):
        return json.loads(p.read_text()) if p.is_file() else None

    clear = maybe(layout.metrics / "evaluation_clear.json")
    rob = maybe(layout.metrics / "robustness.json")
    onnx_val = maybe(layout.metrics / "onnx_validation.json")
    bench = maybe(layout.benchmarks / "benchmark.json")
    fp_clear = clear["models"]["fp32"] if clear and "macro_f1" in clear["models"].get("fp32", {}) else None
    q_clear = clear["models"].get("int8_static") if clear else None
    q_clear = q_clear if q_clear and "macro_f1" in q_clear else None
    rob_fp = rob["models"]["fp32"] if rob and "conditions" in rob["models"].get("fp32", {}) else None
    p95 = size_mb = None
    if bench and "results" in bench["models"].get("fp32", {}):
        p95 = bench["models"]["fp32"]["results"]["1"]["p95_ms"]
        size_mb = bench["models"]["fp32"]["size_mb"]
    metrics = flatten_metrics(fp_clear, rob_fp, onnx_val["parity"] if onnx_val else None, q_clear, p95, size_mb)
    arts = {str(layout.fp32): sha256_file(layout.fp32)} if layout.fp32.is_file() else {}
    report = evaluate_gates(metrics, cfgs["gates"]["gates"], arts)
    provenance = (clear or rob or onnx_val or {}).get("data_provenance", "UNKNOWN")
    report |= {"data_provenance": provenance, "metrics_used": metrics}
    if provenance != "real":
        report["warning"] = (
            "Gate decision computed from SYNTHETIC data and unvalidated thresholds: it demonstrates "
            "the mechanism only and must not be read as model acceptance."
        )
    write_json(layout.metrics / "gate_report.json", report)
    if register:
        reg = ModelRegistry(layout.registry)
        v = reg.register(
            "uav-perception",
            {"onnx_fp32": layout.fp32},
            metrics,
            {"data_provenance": provenance, "checkpoint": str(layout.best_ckpt)},
        )
        report["registry_version"] = v
        try:
            reg.promote("uav-perception", v, report)
            report["promotion"] = "production"
        except Exception as exc:
            report["promotion"] = f"rejected: {exc}"
        write_json(layout.metrics / "gate_report.json", report)
    return report


def run_all(cfgs: dict, processed: Path, layout: Layout, register: bool = True) -> dict[str, Any]:
    """train, export+parity, quantize, benchmark, evaluate, robustness, gates. Stops at the first failure."""
    verify_processed(processed).raise_if_failed()
    out: dict[str, Any] = {}
    out["train"] = stage_train(cfgs, processed, layout)
    out["export"] = stage_export(cfgs, processed, layout)
    out["quantize"] = stage_quantize(cfgs, processed, layout)
    out["benchmark"] = stage_benchmark(cfgs, processed, layout)
    out["evaluate"] = stage_evaluate(cfgs, processed, layout)
    out["robustness"] = stage_evaluate(cfgs, processed, layout, robustness=True)
    out["gates"] = stage_gates(cfgs, layout, register)
    return out


def default_paths(cfgs: dict) -> dict[str, Path]:
    p = cfgs["dataset"]["dataset"]["paths"]
    return {k: resolve_path(v) for k, v in p.items()}
