"""Generate Markdown reports and figures from stored result artifacts. Nothing is typed in by hand: when an artifact
is absent the report says ``NOT MEASURED`` instead of inventing a value."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from uav_mlops.data.checksum import atomic_write_text  # noqa: E402
from uav_mlops.pipeline import NOT_MEASURED, Layout  # noqa: E402


def _j(p: Path) -> dict[str, Any] | None:
    return json.loads(p.read_text()) if p.is_file() else None


def _banner(provenance: str | None) -> str:
    if provenance is None:
        return f"> **{NOT_MEASURED}**: no result artifact found for this report.\n\n"
    if provenance == "real":
        return "> Data provenance: real AU-AIR data as supplied by the user.\n\n"
    return (
        f"> **DATA PROVENANCE: {provenance}.** These numbers come from a deterministic synthetic fixture and say "
        "nothing about AU-AIR performance. They show that the pipeline machinery works.\n\n"
    )


def _fig(path: Path, fig) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path.name


def _bar(ax, labels, values, title, ylabel, fmt="{:.3f}"):
    bars = ax.bar(labels, values, color="#4C72B0")
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", rotation=30)
    for b, v in zip(bars, values, strict=True):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height(), fmt.format(v), ha="center", va="bottom", fontsize=8)


def _table(header: list[str], rows: list[list[Any]]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out) + "\n\n"


def _f(x: Any, nd: int = 4) -> str:
    return f"{x:.{nd}f}" if isinstance(x, (int, float)) else str(x)


def generate_reports(layout: Layout, cfgs: dict, processed_dir: Path | None = None) -> list[Path]:
    from uav_mlops.data.processed import load_dataset_manifest

    out_dir, fig_dir = layout.reports, layout.figures
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    train = _j(layout.checkpoints / "train_report.json")
    onnx_val = _j(layout.metrics / "onnx_validation.json")
    quant = _j(layout.metrics / "quantization.json")
    bench = _j(layout.benchmarks / "benchmark.json")
    rob = _j(layout.metrics / "robustness.json")
    gates = _j(layout.metrics / "gate_report.json")
    audit = _j(layout.metrics / "dataset_audit.json")
    manifest = None
    if processed_dir and (Path(processed_dir) / "dataset_manifest.json").is_file():
        manifest = load_dataset_manifest(processed_dir)

    def emit(name: str, text: str) -> None:
        p = out_dir / name
        atomic_write_text(p, text)
        written.append(p)

    # ---- dataset
    t = "# Dataset report\n\n" + _banner(manifest["data_provenance"] if manifest else None)
    if audit and audit.get("status") == "audited":
        a = audit["annotations"]
        t += (
            f"Annotation audit ({a['data_provenance']}): {a['n_frames']} frames, {a['n_boxes_in_file']} boxes, "
            f"{a['n_boxes_valid']} valid, {a['n_groups']} source groups; matches documented frame count: "
            f"{a['matches_documented_frame_count']}.\n\nLicense block found in file: `{a['license_block_in_file']}`\n\n"
        )
    elif audit:
        t += f"Annotation audit: **{audit['status']}** ({audit.get('reason')}).\n\n"
    if manifest:
        cc = manifest["class_counts_per_split"]
        classes = manifest["class_names"]
        t += f"Crop spec: `{manifest['crop']}`. Config hash `{manifest['config_hash'][:12]}`.\n\n"
        t += _table(["class"] + list(cc), [[c] + [cc[s].get(c, 0) for s in cc] for c in classes])
        t += "Rejected boxes by reason: `" + json.dumps(manifest["rejected"]) + "`\n\n"
        fig, ax = plt.subplots(figsize=(8, 4))
        bottom = np.zeros(len(classes))
        for s in cc:
            vals = np.array([cc[s].get(c, 0) for c in classes])
            ax.bar(classes, vals, bottom=bottom, label=s)
            bottom += vals
        ax.set_title("Crops per class and split")
        ax.set_ylabel("crops (count)")
        ax.legend()
        ax.tick_params(axis="x", rotation=30)
        t += f"![class distribution](../figures/{_fig(fig_dir / 'class_distribution.png', fig)})\n\n"
        t += "*Provenance: dataset_manifest.json. Interpretation: imbalance across classes motivates macro-F1 over accuracy.*\n"
    else:
        t += f"Processed dataset statistics: **{NOT_MEASURED}** (run `dataset prepare` on real AU-AIR files).\n"
    emit("dataset_report.md", t)

    # ---- training
    t = "# Training report\n\n" + _banner(train["data_provenance"] if train else None)
    if train:
        h = train["history"]
        t += (
            f"Best epoch {train['best_epoch']} ({train['selection_metric']}={_f(train['best_val_metric'])}), "
            f"{train['epochs_run']} epochs, {train['training_duration_s']:.1f} s, early stop: {train['stopped_early']}.\n\n"
        )
        t += _table(
            ["split", "accuracy", "macro F1", "weighted F1"],
            [
                [s, _f(train[s]["accuracy"]), _f(train[s]["macro_f1"]), _f(train[s]["weighted_f1"])]
                for s in ("val", "test")
            ],
        )
        ep = [r["epoch"] for r in h]
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
        ax[0].plot(ep, [r["train_loss"] for r in h], label="train")
        ax[0].plot(ep, [r["val_loss"] for r in h], label="val")
        ax[0].set_title("Loss")
        ax[0].set_xlabel("epoch")
        ax[0].set_ylabel("cross-entropy")
        ax[0].legend()
        ax[1].plot(ep, [r["val_accuracy"] for r in h], label="val accuracy")
        ax[1].plot(ep, [r["val_macro_f1"] for r in h], label="val macro F1")
        ax[1].set_title("Validation metrics")
        ax[1].set_xlabel("epoch")
        ax[1].set_ylabel("score")
        ax[1].legend()
        t += f"![curves](../figures/{_fig(fig_dir / 'training_curves.png', fig)})\n\n"
        cm = np.array(train["test"]["confusion_matrix"])
        names = train["test"]["class_names"]
        fig, ax = plt.subplots(figsize=(6, 5))
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(len(names)), names, rotation=45, ha="right")
        ax.set_yticks(range(len(names)), names)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.set_title("Test confusion matrix (PyTorch checkpoint)")
        fig.colorbar(im)
        t += f"![confusion](../figures/{_fig(fig_dir / 'confusion_matrix.png', fig)})\n\n"
        pc = train["test"]["per_class"]
        fig, ax = plt.subplots(figsize=(8, 3.6))
        x = np.arange(len(names))
        w = 0.27
        for i, k in enumerate(("precision", "recall", "f1")):
            ax.bar(x + (i - 1) * w, [pc[c][k] for c in names], w, label=k)
        ax.set_xticks(x, names, rotation=30)
        ax.set_title("Per-class test metrics")
        ax.set_ylabel("score")
        ax.legend()
        t += f"![per class](../figures/{_fig(fig_dir / 'per_class_metrics.png', fig)})\n\n"
        errs = [
            (names[i], names[j], int(cm[i, j]))
            for i in range(len(names))
            for j in range(len(names))
            if i != j and cm[i, j]
        ]
        errs.sort(key=lambda e: -e[2])
        t += (
            "Most frequent confusions (true -> predicted, count): "
            + (", ".join(f"{a}->{b}: {n}" for a, b, n in errs[:5]) or "none")
            + "\n\n"
        )
        t += f"Run id: `{train['run_id']}`. Environment: python {train['environment']['python']}, torch {train['environment']['packages'].get('torch')}.\n"
    else:
        t += f"Training results: **{NOT_MEASURED}**.\n"
    emit("training_report.md", t)

    # ---- onnx
    t = "# ONNX validation report\n\n" + _banner(onnx_val["data_provenance"] if onnx_val else None)
    if onnx_val:
        e, p = onnx_val["export"], onnx_val["parity"]
        t += (
            f"Exporter `{e['exporter']}`, opset {e['opset_in_model']}, torch {e['torch_version']}, onnx {e['onnx_version']}; "
            f"input `{e['input']}`, output `{e['output']}`; {e['n_nodes']} nodes; SHA-256 `{e['sha256'][:16]}...`.\n\n"
        )
        t += f"Tolerance: |diff| <= atol {p['tolerances']['atol']} + rtol {p['tolerances']['rtol']}*|ref|; passed: **{p['passed']}**.\n\n"
        t += _table(
            ["input set", "max abs err", "mean abs err", "max rel err", "agreement", "n"],
            [
                [
                    k,
                    f"{v['max_abs_error']:.2e}",
                    f"{v['mean_abs_error']:.2e}",
                    f"{v['max_rel_error']:.2e}",
                    _f(v["prediction_agreement"], 3),
                    v["n_samples"],
                ]
                for k, v in p["per_input_set"].items()
            ],
        )
    else:
        t += f"ONNX export and parity: **{NOT_MEASURED}**.\n"
    emit("onnx_validation_report.md", t)

    # ---- quantization
    t = "# Quantization report\n\n" + _banner(quant["data_provenance"] if quant else None)
    if quant:
        s, d, a = quant["static"], quant["dynamic"], quant["accuracy"]
        t += (
            f"Static QDQ calibrated on `{s['calibration']['split']}` ({s['calibration']['n_samples']} samples, "
            f"{s['calibration']['method']}, per-channel={s['per_channel']}). Evaluation on `{quant['evaluation_split']}`.\n\n"
        )
        t += _table(
            ["model", "size (MB)", "compression", "accuracy", "macro F1", "max |logit diff|", "agreement w/ FP32"],
            [
                [
                    "fp32",
                    _f(s["fp32_bytes"] / 2**20, 3),
                    "1.00",
                    _f(a["fp32"]["accuracy"]),
                    _f(a["fp32"]["macro_f1"]),
                    "-",
                    "-",
                ],
                [
                    "int8 static",
                    _f(s["int8_bytes"] / 2**20, 3),
                    _f(s["compression_ratio"], 2),
                    _f(a["int8_static"]["accuracy"]),
                    _f(a["int8_static"]["macro_f1"]),
                    _f(quant["numerical_drift_vs_fp32"]["int8_static"]["max_abs_logit_diff"], 3),
                    _f(quant["numerical_drift_vs_fp32"]["int8_static"]["prediction_agreement_with_fp32"], 3),
                ],
                [
                    "int8 dynamic",
                    _f(d["int8_bytes"] / 2**20, 3),
                    _f(d["compression_ratio"], 2),
                    _f(a["int8_dynamic"]["accuracy"]),
                    _f(a["int8_dynamic"]["macro_f1"]),
                    _f(quant["numerical_drift_vs_fp32"]["int8_dynamic"]["max_abs_logit_diff"], 3),
                    _f(quant["numerical_drift_vs_fp32"]["int8_dynamic"]["prediction_agreement_with_fp32"], 3),
                ],
            ],
        )
        t += f"Operators after static quantization: `{s['quantization_ops_present']}`; Conv still FP32: {s['conv_still_fp32']}.\n\n"
        t += f"Operators after dynamic quantization: `{d['quantization_ops_present']}`.\n\n"
        names = list(quant["per_class_f1_delta_static"])
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
        _bar(
            ax[0],
            ["fp32", "int8 static", "int8 dynamic"],
            [a[k]["macro_f1"] for k in ("fp32", "int8_static", "int8_dynamic")],
            "Macro F1 by precision",
            "macro F1",
        )
        _bar(
            ax[1],
            ["fp32", "int8 static", "int8 dynamic"],
            [s["fp32_bytes"] / 2**20, s["int8_bytes"] / 2**20, d["int8_bytes"] / 2**20],
            "Model size",
            "MB",
            "{:.2f}",
        )
        t += f"![quantization](../figures/{_fig(fig_dir / 'quantization_comparison.png', fig)})\n\n"
        t += (
            "Per-class F1 change (static INT8 minus FP32): "
            + ", ".join(f"{c}: {quant['per_class_f1_delta_static'][c]:+.3f}" for c in names)
            + "\n"
        )
    else:
        t += f"Quantization results: **{NOT_MEASURED}**.\n"
    emit("quantization_report.md", t)

    # ---- benchmark
    t = "# Benchmark report\n\n" + _banner(bench["data_provenance"] if bench else None)
    if bench:
        t += f"**Scope:** {bench['scope_note']}\n\n"
        ctx = next((m["context"] for m in bench["models"].values() if "context" in m), None)
        if ctx:
            t += (
                f"Host: {ctx['cpu_model']}, {ctx['logical_cores']} logical cores, INT8-relevant flags {ctx['int8_relevant_flags']}; "
                f"{ctx['os']}; python {ctx['python']}; onnxruntime {ctx['onnxruntime']}; provider {ctx['execution_provider']}; "
                f"intra-op threads {ctx['intra_op_threads']}; timer {ctx['timer']}.\n\n"
            )
        rows, labels, p95, thr = [], [], [], []
        for k, m in bench["models"].items():
            if "results" not in m:
                rows.append([k, NOT_MEASURED, "", "", "", "", ""])
                continue
            for bs, r in m["results"].items():
                rows.append(
                    [
                        k,
                        bs,
                        _f(r["p50_ms"], 3),
                        _f(r["p95_ms"], 3),
                        _f(r["p99_ms"], 3),
                        _f(r["throughput_samples_per_s"], 1),
                        _f(m["memory"]["session_rss_mb"], 1) if bs == "1" else "",
                    ]
                )
            labels.append(k)
            p95.append(m["results"]["1"]["p95_ms"])
            thr.append(m["results"]["1"]["throughput_samples_per_s"])
        t += _table(["model", "batch", "p50 ms", "p95 ms", "p99 ms", "throughput /s", "session RSS MB (bs1)"], rows)
        t += (
            f"Method: {next(iter(bench['models'].values())).get('memory', {}).get('method', NOT_MEASURED)}. "
            "Warm-up runs are excluded from statistics; percentiles are over all measured runs.\n\n"
        )
        fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
        _bar(ax[0], labels, p95, "p95 latency, batch 1", "ms", "{:.2f}")
        _bar(ax[1], labels, thr, "Throughput, batch 1", "samples/s", "{:.0f}")
        _bar(
            ax[2],
            labels,
            [bench["models"][k]["memory"]["session_rss_mb"] for k in labels],
            "Session RSS growth",
            "MB",
            "{:.0f}",
        )
        t += f"![benchmark](../figures/{_fig(fig_dir / 'benchmark_comparison.png', fig)})\n\n"
        fastest = min(labels, key=lambda k: bench["models"][k]["results"]["1"]["p95_ms"]) if labels else None
        t += f"Lowest p95 at batch 1 on this host: **{fastest}**. INT8 is not assumed faster; compare the table.\n"
    else:
        t += f"Benchmark results: **{NOT_MEASURED}**.\n"
    emit("benchmark_report.md", t)

    # ---- robustness
    t = "# Robustness report\n\n" + _banner(rob["data_provenance"] if rob else None)
    if rob:
        t += "Controlled deterministic image perturbations on crops; **not** a physical UAV simulation.\n\n"
        fig, ax = plt.subplots(figsize=(9, 3.8))
        w = 0.38
        for i, (label, m) in enumerate(rob["models"].items()):
            if "conditions" not in m:
                t += f"{label}: **{NOT_MEASURED}** ({m.get('reason')})\n\n"
                continue
            conds = list(m["conditions"])
            t += f"### {label} (seed {m['seed']}, {m['n_samples']} samples)\n\n"
            t += _table(
                ["condition", "params", "accuracy", "macro F1", "macro F1 drop vs clear"],
                [
                    [
                        c,
                        f"`{m['conditions'][c]['params']}`",
                        _f(m["conditions"][c]["accuracy"]),
                        _f(m["conditions"][c]["macro_f1"]),
                        _f(m["conditions"][c]["macro_f1_drop_vs_clear"]),
                    ]
                    for c in conds
                ],
            )
            ax.bar(
                np.arange(len(conds)) + (i - 0.5) * w, [m["conditions"][c]["macro_f1"] for c in conds], w, label=label
            )
            ax.set_xticks(range(len(conds)), conds, rotation=30)
        ax.set_title("Macro F1: clear vs degraded conditions")
        ax.set_ylabel("macro F1")
        ax.legend()
        t += f"![robustness](../figures/{_fig(fig_dir / 'robustness_comparison.png', fig)})\n"
    else:
        t += f"Robustness results: **{NOT_MEASURED}**.\n"
    emit("robustness_report.md", t)

    # ---- promotion
    t = "# Model promotion report\n\n" + _banner(gates["data_provenance"] if gates else None)
    if gates:
        t += (
            f"Decision: **{'PASS' if gates['passed'] else 'FAIL'}** ({gates['n_failed']} of {gates['n_gates']} gates failed). "
            f"Threshold status: `{gates['threshold_status']}`.\n\n"
        )
        if gates.get("warning"):
            t += f"> {gates['warning']}\n\n"
        t += _table(
            ["gate", "metric", "value", "comparison", "threshold", "result", "note"],
            [
                [
                    r["name"],
                    r["metric"],
                    _f(r["value"]),
                    r["comparison"],
                    r["threshold"],
                    "pass" if r["passed"] else "**FAIL**",
                    r["reason"],
                ]
                for r in gates["results"]
            ],
        )
        if "promotion" in gates:
            t += f"Registry: version {gates.get('registry_version')} -> `{gates['promotion']}`.\n\n"
        fig, ax = plt.subplots(figsize=(8, 0.5 + 0.4 * len(gates["results"])))
        ax.barh(
            [r["name"] for r in gates["results"]],
            [1 if r["passed"] else 0 for r in gates["results"]],
            color=["#55A868" if r["passed"] else "#C44E52" for r in gates["results"]],
        )
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 1], ["fail", "pass"])
        ax.set_title("Quality-gate results")
        t += f"![gates](../figures/{_fig(fig_dir / 'gate_results.png', fig)})\n"
    else:
        t += f"Gate results: **{NOT_MEASURED}**.\n"
    emit("model_promotion_report.md", t)

    # ---- final
    prov = next((d["data_provenance"] for d in (train, onnx_val, quant, bench, rob, gates) if d), None)
    t = "# Final engineering report (generated)\n\n" + _banner(prov)
    t += _table(
        ["stage", "artifact", "status"],
        [
            ["dataset", "dataset_manifest.json", "measured" if manifest else NOT_MEASURED],
            ["training", "train_report.json", "measured" if train else NOT_MEASURED],
            [
                "ONNX + parity",
                "onnx_validation.json",
                ("passed" if onnx_val["parity"]["passed"] else "FAILED") if onnx_val else NOT_MEASURED,
            ],
            ["quantization", "quantization.json", "measured" if quant else NOT_MEASURED],
            ["benchmark", "benchmark.json", "measured (host only)" if bench else NOT_MEASURED],
            ["robustness", "robustness.json", "measured" if rob else NOT_MEASURED],
            ["quality gates", "gate_report.json", ("PASS" if gates["passed"] else "FAIL") if gates else NOT_MEASURED],
        ],
    )
    t += (
        "See `docs/reports/final_delivery_report.md` for the engineering assessment, validation status of Docker, "
        "Kubernetes and GitLab CI, and limitations.\n"
    )
    emit("final_engineering_report.md", t)
    return written
