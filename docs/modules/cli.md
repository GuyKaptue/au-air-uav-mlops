# Module: `cli`

Command-line entry point (`uav-mlops` / `python -m uav_mlops.cli`).

## Public API

- `build_parser`
- `dispatch`
- `main`

## Behaviour and failure modes

Exit codes: 0 success, 1 a parity check or gate failed, 2 an expected domain error. Unexpected exceptions are not
swallowed. Overrides: `--set section.key=value`.

## Tests

`tests/integration` (run `python -m pytest tests/integration -q`). `tests/unit/docs/test_module_docs.py` checks that every symbol listed above exists.

## Limits

Commands for real data need AU-AIR files (see docs/operations/dataset_placement.md).
