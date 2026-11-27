# Module: `registry`

Local JSON model registry with checksum-verified candidate to production promotion.

## Public API

- `ModelRegistry`
- `RegistryError`
- `PromotionRejected`

## Behaviour and failure modes

Promotion re-hashes registered artifacts and requires a passing gate report; otherwise `PromotionRejected` and the
model stays `candidate`. History events are appended.

## Tests

`tests/unit/registry` (run `python -m pytest tests/unit/registry -q`). `tests/unit/docs/test_module_docs.py` checks that every symbol listed above exists.

## Limits

Not a production governance system: no access control, no concurrency guarantees.
