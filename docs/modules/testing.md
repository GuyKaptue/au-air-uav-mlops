# Module: `testing`

Deterministic SYNTHETIC AU-AIR-format fixtures for tests and labelled pipeline validation.

## Public API

- `make_synthetic_auair`
- `SyntheticInfo`
- `CLASS_APPEARANCE`
- `SYNTHETIC_MARKER`

## Behaviour and failure modes

Generated annotation files carry `info.description` starting with `SYNTHETIC`; the marker flows into manifests and
reports. These images are drawn shapes, not AU-AIR samples.

## Tests

`tests/unit/testing` (run `python -m pytest tests/unit/testing -q`). `tests/unit/docs/test_module_docs.py` checks that every symbol listed above exists.

## Limits

Metrics from this data say nothing about AU-AIR.
