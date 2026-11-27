# Reproducibility

- Seeds: `utils/reproducibility.py` seeds python, numpy and torch; the split seed is in `configs/dataset.yaml`.
- Data: the processed manifest records source SHA-256 hashes, config hash, a content fingerprint, and
  `data_provenance` (`SYNTHETIC` or the real value). `dataset verify` re-hashes it.
- Runs: each training run writes `train_report.json` with the environment (python, package versions) and config.
- Determinism limits: bit-exact results across different CPUs, torch builds or thread counts are **not** guaranteed;
  parity checks use a tolerance (|diff| <= atol + rtol*|ref|) rather than equality.
- Benchmarks are host-only, with fixed thread count recorded alongside CPU model and flags.
- Reproduce a synthetic run: `make synthetic-pipeline` (labelled SYNTHETIC).
