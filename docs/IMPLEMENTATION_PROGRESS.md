# Implementation Progress

Last updated: 2026-11-23. Only items backed by an executed check are marked done.

## Gate status

| Gate | Status | Evidence |
|---|---|---|
| 0 Research and dataset audit | Done for document-level sources; **real-schema audit NOT VALIDATED** (no AU-AIR files) | `docs/research/*.md` (6 files) |
| 1 Architecture docs | Done: `docs/architecture/*` (5 docs, 3 rendered diagrams) | files present |
| 2 Foundation | Done: `pyproject.toml`, `utils/*`, all nine configs, CLI, Makefile, `.gitignore`, `.env.example` | unit tests |
| 3 Data pipeline | Code and tests done: `checksum`, `download`, `annotation_parser`, `preprocess`, `splits`, `prepare_auair`, `processed`, `dataset`, plus `testing/synthetic_auair` | 115 unit tests pass, all on SYNTHETIC data |
| 4 Model and training | Code and tests done: `models/{backbone,model_factory}`, `training/{metrics,checkpoint,trainer,train}`, `configs/{model,train}.yaml`. Trained **only on SYNTHETIC data** | 81 more unit tests |
| 5 Experiment tracking | Done: `tracking/{base,mlflow_tracker}`; real MLflow (SQLite) run executed in a test and read back. Local tracking only, **no registry claimed** | `tests/unit/tracking`, `test_train.py` |
| 6 ONNX export, parity, quantization, benchmark | Done: `export/*`, `benchmarking/*`; negative tests (corrupted ONNX fails parity, val/test calibration refused) | unit tests |
| 7 Robustness, gates, registry | Done: `evaluation/*`, `registry/model_registry.py`; missing metric fails gate; failed gates block promotion. Thresholds `PROPOSED_NOT_VALIDATED` | unit tests |
| 8 FastAPI service, Docker, K8s | Service done and tested (live process test). Dockerfile and K8s manifests written: **Docker build BLOCKED** (proxy blocks Docker Hub), **K8s NOT VALIDATED** (no kind/kubectl) | `tests/deployment` |
| 9 CLI, pipeline, reports, Makefile, CI | Done: `cli`, `pipeline`, `reporting`, `Makefile`, `.gitlab-ci.yml` (**NOT VALIDATED on a runner**, local YAML parse only), `.gitignore`, `.env.example`. 4 CLI integration tests on SYNTHETIC data | `tests/integration` |
| 10 Notebooks | Done: 13 notebooks + `build_notebooks.py`, `run_notebooks.py`; **all 13 execute clean in REAL mode** (nbclient, exit 0) after fixing six cell defects (2026-11-27) | `docs/reports/notebook_execution.md`, `tests/unit/notebooks` |
| 11-12 Docs, reports, final audit | Done: `docs/modules/*` (14 module docs + index, symbols checked by tests), operations docs incl. `dataset_placement.md`, test strategy, tutorials, root README, `docs/reports/final_delivery_report.md` | `tests/unit/docs` |

## Executed checks (latest run)

- `pytest tests` (all): **356 passed, 1 skipped, 0 failed** (725 s). The skip is `tests/deployment/test_k8s_schema.py` (`kubernetes_validate` not installed). Includes 4 integration tests and notebook/doc checks.
- `ruff check .`: all checks passed.
- `python notebooks/run_notebooks.py`: **13/13 executed, exit 0**, all in REAL mode (2026-11-27 run).
- `ruff check src tests`: all checks passed. `ruff format --check`: clean.
- Environment: Python 3.13, torch 2.15.0 (default PyPI wheel; the CPU wheel index is blocked by the proxy), onnx 1.23.2,
  onnxruntime 1.29.0, mlflow 3.18.0, 2 CPU cores. Docker CLI present, daemon not yet tested. No `kind`/`kubectl`.

## Corrections made while testing (recorded, not hidden)

- Override parser: PyYAML read `1e-3` as a string; added an explicit scientific-notation conversion plus a test that
  `nan` stays a string.
- A crop-alignment test failed because the synthetic generator paints later boxes over earlier ones. Fixed the test to
  map each box centre through the recorded crop region and skip occluded boxes, instead of loosening the tolerance.
- A split test had wrong expectations (6 groups can satisfy `min_per_class=2`); the splitter was correct, the test was fixed.
- `pyproject.toml`: author/maintainer/URL metadata added (Guy M. Kaptue T.); line length set to 120.

- **BatchNorm finding (real bug class, fixed):** torchvision MobileNetV3 uses BN momentum 0.01. After 30 epochs on a small
  set, eval-mode macro-F1 was 0.028 (single-class output) while the same weights scored 0.92 accuracy with batch
  statistics. Eval mode is what ONNX export and serving use. A first fix raised `bn_momentum` to 0.1 (30 epochs -> 0.865),
  which still left eval mode at chance for the FIRST SIX epochs of a short run: with 8 optimiser steps per epoch the
  exponential average has not converged, and `patience: 5` early stopping killed a run that was learning normally
  (`best_epoch=1`, `clear_macro_f1=0.0278`). BatchNorm statistics now use the cumulative moving average
  (`bn_momentum: null`): the same fixture reaches 0.704 from epoch 1 and the same best value (0.9571), and the pipeline
  gate goes 0.0278 -> 0.8775. Measured in `docs/reports/batchnorm_diagnostic_report.md`.
  Also: 24 optimizer steps are too few for BN to settle at any momentum, so trainer tests use >=100 steps.

- A test assertion I wrote in `test_train.py` was vacuous (a set OR'd with itself); replaced with a real check.
- All trainer results are from SYNTHETIC separable shapes. They demonstrate the machinery, not AU-AIR accuracy.

- **Finding (not a bug):** on SYNTHETIC data the default pipeline run exits 1 because two robustness gates
  (`min_worst_condition_macro_f1`, `max_degradation_drop`) fail: the toy classifier keys on colour and collapses under
  perturbation. The test asserts this failure and that promotion is blocked; the passing path relaxes only those two
  thresholds explicitly.
- Ruff: per-file E501 ignore for `reporting.py` only (long report f-strings).

## Known gaps (honest list)

1. Only the real **annotation file** has been audited (`docs/research/real_annotation_audit.md`): schema OK, 32,823 frames, 132,031 boxes, 8 video groups after fixing the grouping regex, license block is non-commercial. Nothing needing the frames (crops, training, metrics) has been measured: `NOT MEASURED`.
2. Video-identity assumption (timestamp in file name = one video) and image-size agreement are NOT VALIDATED (no frames).
3. Docker build BLOCKED (registry unreachable); Kubernetes and GitLab CI NOT VALIDATED.
4. Gate thresholds are `PROPOSED_NOT_VALIDATED`.
5. Notebooks now run in REAL mode, but on the **80 supplied frames** (332 crops), not the full 32,823-frame dataset; every notebook metric is a small-sample result and is labelled as such.

## Next actions (user)

Supply the AU-AIR frames (annotations are done; `docs/operations/dataset_placement.md`), run `make dataset-audit dataset-prepare pipeline reports notebooks`,
paste back any schema error and the license block, then recalibrate gates.

## Real annotation file audit (2026-11-23)

User supplied `annotations.json`. Found and fixed: grouping regex matched 0 of 32,823 names (real names start with `frame_`); regression test added. Schema parsed without code changes. Feasible split exists but validation has 5 motorbike crops.

## Notebook execution repair (2026-11-27)

`notebooks/_common.py` had been left as a 17-line stub exposing only `Workspace`/`setup`/`show_banner`, while all 13
notebooks call `C.environment_cell`, `C.save_fig`, `C.SEED`, `C.NOT_MEASURED`, `ws.layout`, `ws.cfgs`,
`ws.metric_file` and `ws.save_json`. Restored it on top of the existing `uav_mlops.pipeline` helpers
(`Layout`, `load_configs`, `read_json`, `write_json`, `NOT_MEASURED`) so artifact paths and configuration loading are
not duplicated. `setup()` reads the data provenance from the processed manifest and raises with an actionable message
when that prerequisite is absent, instead of silently substituting synthetic data.

Six genuine cell defects were then fixed in `notebooks/build_notebooks.py` (the source of truth; the `.ipynb` files are
generated from it), each diagnosed from its real traceback:

| Notebook | Root cause | Fix |
|---|---|---|
| 03 | cells used `splits`, `man`, `classes`, `np`, `plt` never defined in that notebook, and `splits_dict` typo | state cell added; `splits_dict` → `splits` |
| 03 | reproducibility cell read `r["label"]` (meta rows carry `class`) and passed the whole split config as `fractions` | uses `r["class"]`, `fractions` + `classes`, and the constraint actually recorded in the manifest (`missing_classes`) |
| 06 | `CropArrayDataset(test.images, test.labels)` — second positional arg is `split`; `predict_onnx` takes an array and returns logits | `predict_onnx(sess, test.images)` + softmax → `preds`/`confs` |
| 08 | batch sweep fed NHWC uint8 to the model (96 vs 3) and used an undefined `sess`; parity input was raw 0..255 | `to_model_input(...)` everywhere, `sess = make_session(fp)` |
| 11 | same `CropArrayDataset`/`predict_onnx` misuse | direct `predict_onnx` + argmax |
| 12 | stray top-level line then indented block (IndentationError); `promote()` called with the wrong signature | registry API used correctly (`register` → `promote`), rejection demonstrated in a temporary registry |
| 13 | unterminated string literal in the invalid-input assertion | closing quote restored |

Verified: `python notebooks/run_notebooks.py` → 13/13 executed, exit 0, all REAL mode; `pytest tests` → 356 passed,
1 skipped (missing `kubernetes_validate`); `ruff check .` → clean.

Still open (unchanged): Docker build blocked (registry unreachable), Kubernetes and GitLab CI not validated,
gate thresholds `PROPOSED_NOT_VALIDATED`, and every result is measured on the 80 supplied frames (332 crops).
