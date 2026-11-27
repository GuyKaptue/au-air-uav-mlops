# Module: `tracking`

Experiment tracking behind a `Tracker` interface: `NullTracker` and a local MLflow (SQLite) implementation.

## Public API

- `Tracker`
- `NullTracker`
- `MlflowTracker`
- `sqlite_uri`
- `get_run_summary`
- `TrackingError`

## Behaviour and failure modes

MLflow failures raise `TrackingError`. Backend is local SQLite plus a local artifact directory; no tracking server and
no production model registry is claimed.

## Tests

`tests/unit/tracking` (run `python -m pytest tests/unit/tracking -q`). `tests/unit/docs/test_module_docs.py` checks that every symbol listed above exists.

## Limits

Offline only; MLflow may attempt a telemetry call that is blocked in restricted networks (harmless).
