# Module: `utils`

Configuration loading with CLI overrides, repository-root resolution, logging, seeding and environment capture.

## Public API

- `load_yaml`
- `load_named`
- `apply_overrides`
- `config_hash`
- `require_keys`
- `repo_root`
- `resolve_path`
- `seed_everything`
- `environment_info`
- `setup_logging`

## Behaviour and failure modes

`apply_overrides` converts scientific notation (`1e-3`) to float and keeps `nan` as a string. `repo_root` honours
`UAV_MLOPS_ROOT`, otherwise searches upward and raises `RepositoryRootError`. `require_keys` raises `ConfigError`
naming the missing keys.

## Tests

`tests/unit/utils` (run `python -m pytest tests/unit/utils -q`). `tests/unit/docs/test_module_docs.py` checks that every symbol listed above exists.

## Limits

Seeding does not guarantee bit-exact results across different hardware or torch builds.
