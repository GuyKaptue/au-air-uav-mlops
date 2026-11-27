# Model release

1. `pipeline run` produces `model_fp32.onnx` plus `.meta.json` (SHA-256, classes, input size, data provenance).
2. `gates check --register` evaluates `configs/gates.yaml` against stored results. A missing metric fails.
3. If all gates pass the local JSON registry (`outputs/registry/registry.json`) promotes candidate -> production after
   re-verifying artifact checksums; otherwise the model stays `candidate` and the CLI exits 1.
4. Gate thresholds are `PROPOSED_NOT_VALIDATED` until recalibrated on a real AU-AIR baseline.
5. This is a local registry, not a production model-governance system.
