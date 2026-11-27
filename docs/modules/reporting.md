# Module: `reporting`

Generates eight Markdown reports and figures from stored JSON artifacts.

## Public API

- `generate_reports`

## Behaviour and failure modes

Missing inputs render as `NOT MEASURED`; reports show `data_provenance` so SYNTHETIC results are never mistaken for
AU-AIR results.

## Tests

`tests/integration` (run `python -m pytest tests/integration -q`). `tests/unit/docs/test_module_docs.py` checks that every symbol listed above exists.

## Limits

Reports reflect only what was executed.
