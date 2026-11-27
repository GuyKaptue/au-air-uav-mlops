# Notebook architecture

Dependency and artifact flow for the 13-notebook UAV perception MLOps suite.

## Dependency graph

```text
01 Dataset Exploration
        |
        v
02 Annotation and Telemetry
        |
        v
03 Preprocessing and Splits   (proven: leakage-free, persisted split_report.json)
        |
        v
04 Augmentation and Simulation (policy.json: training vs evaluation-only conditions)
        |
        v
05 Model Architecture and Training (validates checkpoint contract; training run by `pipeline run`)
        |
        v
06 Training Evaluation and Error Analysis (reads evaluation_clear.json; recomputes metrics + bootstrap CI)
        |
        v
07 MLflow Experiment Tracking (reads local SQLite store; run traceability)
        |
        v
08 ONNX Export and Parity (reads fp32.onnx; re-derives parity via check_parity)
        |
        v
09 INT8 Quantization (reads quantization.json; sizes, latency, op histograms)
        |
        v
10 Edge Inference Benchmarking (live latency/throughput/memory on host; host≠UAV hardware scoping)
        |
        v
11 Simulation Robustness Evaluation (ΔM per condition; class-specific sensitivity)
        |
        v
12 Model Promotion and Registry (gate report; register/reject/versioning; checksum verification)
        |
        v
13 Inference Service and Deployment (FastAPI TestClient; valid + invalid inputs; provenance)
```

This is the recommended conceptual sequence. Notebooks are **independently executable** when their documented prerequisites (pipeline artifacts in `outputs/`) are satisfied — later notebooks read stored artifacts rather than depend on hidden variables from earlier kernels.

## Shared infrastructure

| Module | Responsibility |
|--------|----------------|
| `notebooks/_common.py` | Data-mode detection (`REAL`/`SYNTHETIC`), seed (42), environment fingerprint, `Workspace` (`save_json`, `artifact_dir`, `metric_file`, `require_mode`), `show_banner`, `save_fig`, `environment_cell` |
| `notebooks/build_notebooks.py` | Single source of truth: generates all 13 `.ipynb` files from cell definitions |
| `notebooks/run_notebooks.py` | Executes all 13 notebooks with nbclient; writes `docs/reports/notebook_execution.md` (status, mode, time, cells, artifact dirs, errors) |
| `uav_mlops.pipeline.Layout` | Canonical artifact locations under `outputs/` (`checkpoints`, `onnx`, `metrics`, `benchmarks`, `reports`, `figures`, `registry`, `mlflow`) |

## Artifact flow

Each notebook writes machine-readable artifacts under `outputs/<topic>/` (never into dataset directories):

| Notebook | Artifact (subdir) | Produced by | Consumed by |
|----------|-------------------|-------------|-------------|
| 01 | `dataset_exploration/summary.json` | `ws.save_json` | 03 (imbalance context) |
| 02 | `annotation_and_telemetry/annotation_telemetry.json` | `ws.save_json` | — |
| 03 | `preprocessing_splits/split_report.json` | `ws.save_json` | 06/11 (leakage-free basis) |
| 04 | `augmentation_simulation/policy.json`, `image_stats.json` | `ws.save_json` | 11 (conditions) |
| 05 | `model_training/model_training.json` | `ws.save_json` | — |
| 06 | `evaluation_error_analysis/error_analysis.json` | `ws.save_json` | — |
| 07 | `mlflow_tracking/mlflow_tracking.json` | `ws.save_json` | — |
| 08 | `onnx_parity/parity_recheck.json` | `ws.save_json` | — |
| 09 | `quantization/quantization_analysis.json` | `ws.save_json` | 10 |
| 10 | `edge_benchmarking/benchmark_analysis.json` | `ws.save_json` | — |
| 11 | `robustness_evaluation/robustness_analysis.json` | `ws.save_json` | — |
| 12 | `promotion_registry/promotion_report.json` | `ws.save_json` | — |
| 13 | `inference_service/service_report.json` | `ws.save_json` | — |

Pipeline-produced artifacts (consumed by notebooks):

| Artifact | Produced by | Consumed by |
|----------|-------------|-------------|
| `outputs/metrics/gate_report.json` | `pipeline run` (`evaluate_gates`) | 12 |
| `outputs/metrics/evaluation_clear.json` | `pipeline run` (`evaluate_session`) | 06 |
| `outputs/metrics/onnx_validation.json` | `pipeline run` (`stage_export`) | 08 |
| `outputs/metrics/quantization.json` | `pipeline run` (`stage_quantize`) | 09 |
| `outputs/metrics/robustness.json` | `pipeline run` (`evaluate_conditions`) | 11 |
| `outputs/metrics/dataset_audit.json` | `pipeline run` | 01 |
| `outputs/checkpoints/<run>/best.pt` + `train_report.json` | `pipeline run` (`stage_train`) | 05, 06, 08, 12, 13 |
| `outputs/onnx/model_fp32.onnx` (+ int8_static, int8_dynamic) | `pipeline run` | 08, 09, 10, 12, 13 |

## Data modes

- **REAL — AU-AIR DATA**: `data/processed/dataset_manifest.json` exists with `data_provenance == "real"`. All numbers are real AU-AIR measurements (locally available subset: 80 images / 332 crops / 8 classes). This environment ran in REAL mode.
- **SYNTHETIC — SOFTWARE VALIDATION ONLY**: drawn-shape fixture under `notebooks/_work/` (gitignored). Validates machinery only; never presented as AU-AIR findings.

No notebook silently falls back from REAL to SYNTHETIC (`_common.setup()` raises loudly when the processed dataset is missing).

## Figures

Mode-labelled figures are saved under `outputs/figures/` (73 figures produced across the suite). Every figure title carries the `mode_label()` (REAL/SYNTHETIC) per the execution-mode contract.
