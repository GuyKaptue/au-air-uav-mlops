# Model lifecycle

![lifecycle](diagrams/lifecycle.png)

- Training selects the epoch with the best validation macro-F1.
- Export uses the dynamo exporter (opset from `configs/export.yaml`); parity uses |diff| <= atol + rtol*|ref| on logits.
- Static QDQ INT8 is calibrated on **train** samples only; the code refuses val/test.
- Gates (`configs/gates.yaml`) cover accuracy, parity, latency, robustness and artifact integrity. Thresholds are
  `PROPOSED_NOT_VALIDATED`; a missing metric fails.
- Promotion re-verifies SHA-256 of registered artifacts. The registry is a local JSON file, not a governance system.
