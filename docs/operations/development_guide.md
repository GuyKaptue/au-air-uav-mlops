# Development guide

- Layout: code in `src/uav_mlops/<module>/`, configs in `configs/*.yaml`, tests mirror the module tree under
  `tests/unit/<module>/`, module docs in `docs/modules/<module>.md`.
- Configuration: edit YAML or override per run with `--set section.key=value` (e.g. `--set train.epochs=5`).
  Thresholds and sizes are never hard-coded in modules.
- Quality bar: `make lint` and `make test` must pass. `make format` fixes style.
- Fixtures: `uav_mlops.testing.synthetic_auair` generates SYNTHETIC AU-AIR-format data. Tests may use it; anything
  derived from it must be labelled SYNTHETIC and never reported as AU-AIR performance.
- Adding a module: add code, tests, a `docs/modules/<name>.md`, and extend `tests/unit/docs/test_module_docs.py`.
- Adding a gate: add an entry (threshold + justification) to `configs/gates.yaml`; a missing metric fails it.
- Exit codes of the CLI: 0 success, 1 a check/gate failed, 2 an expected error (bad input, missing file).
