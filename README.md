# au-air-uav-mlops

Reproducible **PyTorch → ONNX** perception pipeline for UAV imagery, built on a single dataset (AU-AIR). It covers
data preparation, training, MLflow tracking, ONNX export with parity checks, INT8 quantization, host benchmarking,
robustness evaluation, promotion gates, a FastAPI service, Docker/Kubernetes manifests and GitLab CI.

Author: Guy M. Kaptue T. ([GitHub](https://github.com/GuyKaptue))

## Honest status (read first)

| Area | Status |
|---|---|
| Code, unit, deployment and integration tests | **355 tests pass** (`make test`); ruff clean |
| Pipeline end-to-end | Executed on a **SYNTHETIC** fixture only (drawn shapes, not AU-AIR) |
| Results on real AU-AIR | **NOT MEASURED**: the AU-AIR frames were not available (only the annotation file was) |
| AU-AIR annotation file | **Audited on the real file**: 32,823 frames, 132,031 boxes (documented 132,034), schema parses, 8 video groups, license block is **non-commercial** (`docs/research/real_annotation_audit.md`). The 2.2 GB frames were not available, so crops, training and all metrics stay NOT MEASURED |
| Gate thresholds | `PROPOSED_NOT_VALIDATED` placeholders |
| Docker image build | **BLOCKED** in the authoring environment (base-image registry unreachable); Dockerfile is untested |
| Kubernetes manifests | Schema-valid against Kubernetes 1.30 (offline `kubernetes-validate`); **not deployed** (no cluster) |
| GitLab CI | **NOT VALIDATED** (no runner; local YAML parse only) |
| Notebooks | 13 executed with nbclient on the SYNTHETIC fixture; they switch to REAL mode when prepared AU-AIR data exists |

To get real results, place the AU-AIR files as described in [`docs/operations/dataset_placement.md`](docs/operations/dataset_placement.md).

## What it does

```text
AU-AIR files -> audit/prepare (crops, video-grouped split, SHA-256) -> train (MobileNetV3-Small / ResNet18)
  -> ONNX export (opset 18, dynamic batch) -> parity vs PyTorch -> INT8 (static QDQ, dynamic)
  -> benchmark + robustness -> quality gates -> local registry -> FastAPI + ONNX Runtime
```

The model is an 8-class **object-crop classifier**, not a detector (decision D-01): the project is about the
platform pipeline, not localisation. See [`docs/architecture/system_architecture.md`](docs/architecture/system_architecture.md).

## Quick start

```bash
pip install -e ".[train,dev]"
make lint test                       # lint + all tests
make synthetic-pipeline              # full pipeline on SYNTHETIC data (exit 1 on gates is expected, see below)
```

With real data: `make dataset-audit dataset-prepare dataset-verify pipeline reports`, then `make serve`.

CLI: `python -m uav_mlops.cli {dataset,train,evaluate,export,quantize,benchmark,gates,reports,pipeline,serve} --help`.
Override any config value with `--set section.key=value`. Exit codes: 0 ok, 1 check/gate failed, 2 expected error.

## Repository layout

| Path | Content |
|---|---|
| `src/uav_mlops/` | package (module docs: [`docs/modules/`](docs/modules/README.md)) |
| `configs/` | nine YAML configs (dataset, model, train, export, quantization, benchmark, evaluation, gates, serving) |
| `tests/` | `unit/`, `deployment/`, `integration/` |
| `notebooks/` | 13 notebooks, builder and runner ([README](notebooks/README.md)) |
| `deploy/` | Dockerfile, compose, Kubernetes manifests, serving requirements |
| `docs/` | research, architecture, modules, operations, testing, tutorials, reports |
| `.gitlab-ci.yml`, `Makefile` | CI definition and local tasks |

## Key engineering choices

Full list with reasons in [`docs/research/engineering_decisions.md`](docs/research/engineering_decisions.md).
Highlights: splits grouped by source video (frames are 200 ms apart, so random splits leak); model contains its
own normalisation so training, ONNX and serving share one input contract; scale-aware parity tolerance; INT8
calibration on the train split only (val/test refused); missing metric fails a gate; the serving image has no
PyTorch and verifies the model's SHA-256.

## What the SYNTHETIC run shows (and does not)

On the fixture the pipeline trains, exports, passes parity, quantizes and serves. The default robustness gates
**fail** on it (a colour-keyed toy classifier collapses under perturbation), so `pipeline run` exits 1 and the model
is not promoted; a test asserts exactly this. This demonstrates that the gates can block, nothing about AU-AIR.

## Limitations

Crop classifier without background class; 8 source videos make splits coarse; benchmarks are host-CPU only and not
representative of UAV hardware; perturbations are deterministic stress tests, not a physical simulator; the registry
is a local JSON file, not a production system; MLflow is local SQLite.

## Documentation index

[Research audit](docs/research/research_audit.md) · [Architecture](docs/architecture/system_architecture.md) ·
[Modules](docs/modules/README.md) · [Dataset placement](docs/operations/dataset_placement.md) ·
[Installation](docs/operations/installation.md) · [Development](docs/operations/development_guide.md) ·
[Reproducibility](docs/operations/reproducibility.md) · [Model release](docs/operations/model_release.md) ·
[Troubleshooting](docs/operations/troubleshooting.md) · [Test strategy](docs/testing/test_strategy.md) ·
[Tutorials](docs/tutorials/complete_pipeline_tutorial.md) · [Progress](docs/IMPLEMENTATION_PROGRESS.md) ·
[Final delivery report](docs/reports/final_delivery_report.md)

## Dataset citation and license

Bozcan, I. and Kayacan, E., "AU-AIR: A Multi-modal Unmanned Aerial Vehicle Dataset for Low Altitude Traffic
Surveillance", ICRA 2020, DOI 10.1109/ICRA40945.2020.9196845. The dataset pages say CC-BY, but the `licenses` block inside the annotation file lists **CC BY-NC-SA 2.0 and CC BY-NC 2.0**. Treat the data as non-commercial. The dataset is not redistributed here.
