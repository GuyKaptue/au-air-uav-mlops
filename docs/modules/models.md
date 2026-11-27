# Module: `models`

Backbones (MobileNetV3-Small, ResNet18) wrapped in a `Classifier` that embeds mean/std normalisation, so the input contract is float32 NCHW in [0,1].

## Public API

- `Classifier`
- `build_backbone`
- `set_bn_momentum`
- `build_model`
- `resolve_device`
- `count_parameters`

## Behaviour and failure modes

Unknown backbone or bad config raises `ModelConfigError`. BatchNorm momentum defaults to 0.1 (decision D-16).
`pretrained=False` by default (no download).

## Tests

`tests/unit/models` (run `python -m pytest tests/unit/models -q`). `tests/unit/docs/test_module_docs.py` checks that every symbol listed above exists.

## Limits

No claim about accuracy on real AU-AIR crops.
