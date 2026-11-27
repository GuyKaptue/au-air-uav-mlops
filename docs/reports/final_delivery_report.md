# Final delivery report

Date: 2026-11-23. Scope: `au-air-uav-mlops` per the master implementation prompt. Every claim below is backed by an
executed check unless marked otherwise.

## Executed checks

| Check | Result |
|---|---|
| `pytest tests` (unit, deployment, integration, docs, notebooks) | 355 passed, 0 failed |
| `ruff check src tests notebooks`, `ruff format --check` | clean |
| End-to-end CLI run on SYNTHETIC data | stages succeed; default gates fail on two robustness gates (expected); with those two thresholds relaxed the model is promoted (integration tests) |
| 13 notebooks via nbclient | 13 executed, 0 failed, all in SYNTHETIC mode (`docs/reports/notebook_execution.md`) |
| Live FastAPI process serving a real ONNX file | tested (`tests/deployment`) |

SYNTHETIC-run observations (machinery only): ONNX parity passed (max abs error 4.1e-4 on logits, prediction agreement
1.0); INT8 files are smaller (fp32 6.1 MB, static 1.7 MB, dynamic 1.6 MB); synthetic test macro-F1 0.937. None of these
say anything about AU-AIR.

## Not done / not validated

| Item | Status | Reason |
|---|---|---|
| AU-AIR results that need images (crops, training, accuracy, latency on real crops) | NOT MEASURED | the 2.2 GB frames were not available |
| Image files vs annotation sizes; assumption that the file-name timestamp identifies one video | NOT VALIDATED | needs the frames |
| Annotation schema, grouping regex, license block, class counts, split feasibility | MEASURED on the real annotation file | `docs/research/real_annotation_audit.md`: license is non-commercial; validation has only 5 motorbike crops |
| Docker image build and container run | BLOCKED | Docker Hub unreachable through the proxy; no daemon in the final environment |
| Kubernetes deployment | Schema-valid (K8s 1.30, offline test) but NOT DEPLOYED | no cluster, kind or kubectl |
| GitLab pipeline on a runner | NOT VALIDATED | no runner; YAML parsed locally only |
| Gate thresholds | PROPOSED_NOT_VALIDATED | need a real baseline |
| Target-hardware performance | NOT MEASURED | host CPU only |
| Pretrained weights | not used | download blocked; `pretrained=false` |

## Deviations from the master tree (decision D-15 and others)

`data/augmentation.py` and `benchmarking/throughput.py` were not created; their roles are covered elsewhere (see
`docs/research/engineering_decisions.md`). A per-file E501 lint ignore applies to `reporting.py` and notebooks.

## What the user must do next

1. Download the AU-AIR frames and place them per `docs/operations/dataset_placement.md` (the annotation file is already audited).
2. Run `make dataset-prepare pipeline reports notebooks` on real data and recalibrate the gate thresholds.
3. Build the Docker image on a network that can reach a base-image registry, then try the Kubernetes manifests on a cluster.
