# Troubleshooting

| Symptom | Cause / action |
|---|---|
| `prepare` says a key is missing | Real annotation schema differs from the documented one; see `dataset_placement.md` section 4 |
| `prepare` refuses to split | File names do not match `dataset.grouping.regex`, or a split would miss a class |
| Parity check fails | Compare max abs/rel diff in `outputs/metrics/onnx_validation.json`; do not loosen tolerance without a reason |
| Pipeline exits 1 | A parity check or quality gate failed; read `outputs/metrics/gate_report.json` |
| Pipeline exits 2 | Bad input or missing file; message printed on stderr |
| Eval F1 far below training accuracy | BatchNorm statistics not settled (too few steps); see decision D-16 |
| `docker build` cannot pull the base image | Registry unreachable from the network (proxy); build elsewhere |
| MLflow telemetry connection refused | Harmless in offline environments |
