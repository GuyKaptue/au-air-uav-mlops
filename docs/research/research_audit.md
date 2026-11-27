# Research Audit (Gate 0 result)

Date of audit: 2026-11-22.

## Outcome

Gate 0 is **complete for everything that can be done without the dataset**, and **incomplete for dataset schema
verification**, which requires the real annotation file.

| Area | State |
|---|---|
| Dataset identity, size, classes, telemetry semantics, recording conditions | Verified from the dataset page and paper HTML |
| Dataset annotation JSON schema | **Not verified.** Official API repo unreachable; only a third-party description exists |
| Dataset license | **Unresolved conflict** (CC-BY on the page; NC licenses reportedly inside the JSON) |
| Scientific references | 3 verified (AU-AIR, MobileNetV3, Jacob et al.) plus 1 partly verified (Hendrycks & Dietterich) |
| ONNX Runtime quantization guidance | Verified from official docs |
| torch.onnx exporter behaviour | Verified by inspecting the installed version |
| MLflow, GitLab, Kubernetes, Docker docs | Partially verified (see `source_verification.md`) |

## Things in the original notes that this audit corrects or flags

1. "CC BY 4.0": not confirmed; sources disagree.
2. "~32,000+ frames": the documented figure is 32,823 frames, 132,034 instances.
3. Blueprint export code uses the legacy exporter pattern and a single arbitrary tolerance.
4. Blueprint suggests a `clear/background` class; AU-AIR has no background annotations. No such class is created.
5. Blueprint's dynamic quantization is not the documented best fit for a CNN.
6. Blueprint's random-crop split would leak near-duplicate frames.
7. The blueprint's `224x224` crop default is replaced by a provisional 96 px pending box-size measurement.

## Blockers

- B-1: AU-AIR images and annotations unavailable in the build environment (network allow-list). User must supply them:
  `docs/operations/dataset_placement.md`.
- B-2: Official AU-AIR GitHub repo unreachable (needs GitHub credentials).
- B-3: No Kubernetes tooling found on PATH; Docker daemon availability to be tested.
- B-4: PyTorch CPU wheel index blocked; installed the default PyPI torch wheel.

## Next

Gate 1 (architecture), then Gate 2 onward, with all dataset-dependent results reported as `NOT MEASURED`.
