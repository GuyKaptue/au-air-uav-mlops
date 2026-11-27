# Module: `training`

Training loop (AdamW, cosine schedule, early stopping on validation macro-F1), metrics, checkpoints and the `run_training` entry point.

## Public API

- `run_training`
- `fit`
- `evaluate`
- `predict`
- `build_optimizer`
- `build_scheduler`
- `inverse_frequency_weights`
- `classification_metrics`
- `confusion_matrix`
- `save_checkpoint`
- `load_checkpoint`

## Behaviour and failure modes

Macro-F1 is the selection metric because of class imbalance. Checkpoints store config and class names; loading
validates them (`CheckpointError`). Non-finite loss raises `TrainingError`.

## Tests

`tests/unit/training` (run `python -m pytest tests/unit/training -q`). `tests/unit/docs/test_module_docs.py` checks that every symbol listed above exists.

## Limits

Trainer tests use SYNTHETIC separable shapes; they show the machinery works, not AU-AIR accuracy. At least ~100
optimizer steps are needed for eval-mode BatchNorm to settle.
