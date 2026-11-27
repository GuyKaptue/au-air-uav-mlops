# Module: `pipeline`

Stage orchestration: audit, prepare, train, export+parity, quantize, benchmark, evaluate, gates, and `run_all`.

## Public API

- `Layout`
- `load_configs`
- `stage_dataset_audit`
- `stage_prepare`
- `stage_train`
- `stage_export`
- `stage_quantize`
- `stage_benchmark`
- `stage_evaluate`
- `stage_gates`
- `run_all`
- `StageError`

## Behaviour and failure modes

Stores each stage's JSON under `outputs/metrics`. `run_all` stops at the first failing stage. Gate evaluation reads
stored results, so a skipped stage yields missing metrics and a failed gate.

## Tests

`tests/integration` (run `python -m pytest tests/integration -q`). `tests/unit/docs/test_module_docs.py` checks that every symbol listed above exists.

## Limits

See the integration tests for the SYNTHETIC end-to-end run.
