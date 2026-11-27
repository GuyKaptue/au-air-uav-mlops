"""Command line interface: ``python -m uav_mlops.cli <command>``.

Exit codes: 0 success, 1 a validation/gate/parity check failed, 2 a prerequisite (data, artifact, config) is missing
or the invocation is invalid. Unexpected exceptions are NOT caught, so bugs show a traceback.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from uav_mlops import pipeline as pl
from uav_mlops.data.annotation_parser import AnnotationSchemaError
from uav_mlops.data.checksum import ChecksumError
from uav_mlops.data.download import DownloadError
from uav_mlops.data.prepare_auair import PrepareError
from uav_mlops.data.processed import ProcessedDatasetError, verify_processed
from uav_mlops.data.splits import SplitError
from uav_mlops.export.export_onnx import ExportError
from uav_mlops.export.parity import ParityError
from uav_mlops.export.quantize_onnx import QuantizationError
from uav_mlops.registry.model_registry import RegistryError
from uav_mlops.tracking.base import TrackingError
from uav_mlops.training.checkpoint import CheckpointError
from uav_mlops.training.trainer import TrainingError
from uav_mlops.utils.config import ConfigError
from uav_mlops.utils.logging import get_logger, setup_logging

log = get_logger("cli")
EXPECTED_ERRORS = (
    pl.StageError,
    ConfigError,
    ProcessedDatasetError,
    ChecksumError,
    AnnotationSchemaError,
    PrepareError,
    SplitError,
    DownloadError,
    CheckpointError,
    TrainingError,
    ExportError,
    QuantizationError,
    RegistryError,
    TrackingError,
    FileNotFoundError,
)
FAILED_CHECKS = (ParityError,)


def _common() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--out-root", help="directory that holds outputs/ (default: repository root)")
    p.add_argument("--run-name", default="baseline")
    p.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="section.key=value",
        help="override a configuration value (repeatable)",
    )
    p.add_argument("--processed-dir", help="prepared dataset directory (default: configs/dataset.yaml)")
    p.add_argument("--log-level", default="INFO")
    return p


def build_parser() -> argparse.ArgumentParser:
    common = _common()
    ap = argparse.ArgumentParser(prog="uav_mlops", description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)

    ds = sub.add_parser("dataset", help="dataset operations").add_subparsers(dest="action", required=True)
    for name in ("audit", "prepare", "verify"):
        p = ds.add_parser(name, parents=[common])
        p.add_argument("--annotations")
        p.add_argument("--images")
        if name == "prepare":
            p.add_argument("--hash-images", action="store_true")
    p = ds.add_parser("synthetic", parents=[common], help="write a SYNTHETIC fixture (NOT AU-AIR) for validation")
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)

    p = sub.add_parser("train", parents=[common])
    p.add_argument("--resume", action="store_true")
    p.add_argument("--no-mlflow", action="store_true")

    p = sub.add_parser("evaluate", parents=[common])
    p.add_argument("what", nargs="?", choices=["clear", "robustness"], default="clear")

    p = sub.add_parser("export", parents=[common]).add_subparsers(dest="target", required=True)
    p.add_parser("onnx", parents=[common])
    sub.add_parser("quantize", parents=[common])
    sub.add_parser("benchmark", parents=[common])

    g = sub.add_parser("gates").add_subparsers(dest="action", required=True)
    p = g.add_parser("check", parents=[common])
    p.add_argument("--register", action="store_true", help="register the model and attempt promotion")

    sub.add_parser("reports", parents=[common])
    p = sub.add_parser("pipeline", parents=[common])
    p.add_argument("action", choices=["run"])
    p = sub.add_parser("serve", parents=[common])
    p.add_argument("--model")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    return ap


def _processed(args, cfgs) -> Path:
    return Path(args.processed_dir) if args.processed_dir else pl.default_paths(cfgs)["processed_dir"]


def _print(obj: Any) -> None:
    print(json.dumps(obj, indent=2, sort_keys=True, default=str))


def dispatch(args: argparse.Namespace) -> int:
    cfgs = pl.load_configs(args.overrides) if hasattr(args, "overrides") else None
    layout = pl.Layout(getattr(args, "out_root", None), getattr(args, "run_name", "baseline"))
    cmd = args.command
    if cmd == "dataset":
        paths = pl.default_paths(cfgs)
        ann = Path(args.annotations) if getattr(args, "annotations", None) else paths["annotations_file"]
        img = Path(args.images) if getattr(args, "images", None) else paths["images_dir"]
        processed = _processed(args, cfgs)
        if args.action == "audit":
            out = pl.stage_dataset_audit(cfgs, ann, img, layout)
            _print(out)
            if out["status"] != "audited":
                print(
                    f"NOT VALIDATED: AU-AIR annotations not found at {ann}. See docs/operations/dataset_placement.md",
                    file=sys.stderr,
                )
                return 2
            return 0
        if args.action == "prepare":
            _print(pl.stage_prepare(cfgs, ann, img, processed, layout, args.hash_images))
            return 0
        if args.action == "verify":
            res = verify_processed(processed)
            _print({"ok": res.ok, "checked": res.checked, "missing": res.missing, "mismatched": res.mismatched})
            return 0 if res.ok else 1
        from uav_mlops.testing.synthetic_auair import make_synthetic_auair

        info = make_synthetic_auair(args.out, cfgs["dataset"]["dataset"]["classes"], seed=args.seed)
        _print(
            {
                "synthetic": True,
                "annotations": str(info.annotations_file),
                "images": str(info.images_dir),
                "note": "SYNTHETIC fixture; not AU-AIR data",
            }
        )
        return 0
    if cmd == "train":
        rep = pl.stage_train(cfgs, _processed(args, cfgs), layout, args.resume, False if args.no_mlflow else None)
        _print(
            {
                "data_provenance": rep["data_provenance"],
                "best_epoch": rep["best_epoch"],
                "best_val_metric": rep["best_val_metric"],
                "epochs_run": rep["epochs_run"],
                "test_macro_f1": rep["test"]["macro_f1"],
                "test_accuracy": rep["test"]["accuracy"],
                "run_id": rep["run_id"],
            }
        )
        return 0
    processed = _processed(args, cfgs) if cmd != "serve" else None
    if cmd == "export":
        _print(pl.stage_export(cfgs, processed, layout)["parity"]["tolerances"])
        return 0
    if cmd == "quantize":
        out = pl.stage_quantize(cfgs, processed, layout)
        _print(out["accuracy"])
        return 0
    if cmd == "benchmark":
        out = pl.stage_benchmark(cfgs, processed, layout)
        _print({k: {"p95_ms_bs1": v.get("results", {}).get("1", {}).get("p95_ms")} for k, v in out["models"].items()})
        return 0
    if cmd == "evaluate":
        pl.stage_evaluate(cfgs, processed, layout, robustness=args.what == "robustness")
        print(f"wrote {layout.metrics}")
        return 0
    if cmd == "gates":
        rep = pl.stage_gates(cfgs, layout, args.register)
        _print({k: rep[k] for k in ("passed", "n_failed", "failures", "threshold_status", "data_provenance")})
        return 0 if rep["passed"] else 1
    if cmd == "pipeline":
        out = pl.run_all(cfgs, processed, layout)
        _print({"gates_passed": out["gates"]["passed"], "data_provenance": out["gates"]["data_provenance"]})
        return 0 if out["gates"]["passed"] else 1
    if cmd == "reports":
        from uav_mlops.reporting import generate_reports

        written = generate_reports(layout, pl.load_configs(args.overrides), processed)
        _print({"written": [str(p) for p in written]})
        return 0
    if cmd == "serve":
        import os

        import uvicorn

        if args.model:
            os.environ["UAV_MODEL_PATH"] = args.model
        uvicorn.run("uav_mlops.serving.service:app_from_env", factory=True, host=args.host, port=args.port)
        return 0
    raise AssertionError(f"unhandled command {cmd}")  # argparse guarantees this is unreachable


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(getattr(args, "log_level", "INFO"))
    try:
        return dispatch(args)
    except FAILED_CHECKS as exc:
        print(f"CHECK FAILED: {exc}", file=sys.stderr)
        return 1
    except EXPECTED_ERRORS as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
