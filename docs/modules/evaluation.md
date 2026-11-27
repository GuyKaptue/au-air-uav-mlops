# Module: `evaluation`

ONNX-based evaluation, deterministic perturbation conditions, robustness evaluation and promotion gates.

## Public API

- `evaluate_session`
- `predict_onnx`
- `evaluate_conditions`
- `build_condition`
- `low_light`
- `low_contrast`
- `fog_haze`
- `motion_blur`
- `sensor_noise`
- `evaluate_gates`
- `flatten_metrics`
- `check_artifact_integrity`
- `GateResult`

## Behaviour and failure modes

Perturbations are seeded and deterministic stress tests, not a physical simulator. A gate whose metric is missing
FAILS. Gate thresholds are `PROPOSED_NOT_VALIDATED`; each has a written justification in `configs/gates.yaml`.

## Tests

`tests/unit/evaluation` (run `python -m pytest tests/unit/evaluation -q`). `tests/unit/docs/test_module_docs.py` checks that every symbol listed above exists.

## Limits

On SYNTHETIC data the robustness gates fail at default thresholds (a toy colour classifier); this is expected and
tested.
