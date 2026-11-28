# Model performance baseline — Phase A audit
Date: 2026-11-27. Data mode: **REAL — AU-AIR DATA** (`data/processed/dataset_manifest.json`, `data_provenance="real"`).

## 1. Current authoritative dataset (on disk)

| Item | Value |
|------|-------|
| Schema | `uav_mlops.dataset_manifest.v1` |
| Provenance | real |
| Classes (8) | human, car, truck, van, motorbike, bicycle, bus, trailer |
| Train crops | 4,827 |
| Val crops | 1,344 |
| Test crops | 2,372 |
| Total | 8,543 |
| Crop size | 96×96 px |
| Content fingerprint | fa7decc173f035c0ba569c2bbc7ae972aa514586737d94f17d0b2c06871a6bfd |

Class support per split (test → train → val):

| Class | test | train | val |
|-------|------:|------:|----:|
| car | 1,446 | 3,207 | 905 |
| human | 102 | 264 | 36 |
| truck | 206 | 282 | 81 |
| van | 220 | 276 | 82 |
| motorbike | 48 | 183 | 29 |
| bicycle | 123 | 262 | 36 |
| bus | 81 | 120 | 122 |
| trailer | 146 | 233 | 53 |

## 2. Stale saved artifacts (NOT the current baseline)

The committed `outputs/metrics/evaluation_clear.json` reports **100 test samples** with `motorbike` support = 0, and `outputs/checkpoints/baseline/train_report.json` reports a **31-sample validation split** where only `car` and `truck` have support. These were produced from an older 80-image AU-AIR subset and **do not match** the current `data/processed` (8,543 crops). They are stale and were excluded from the trustworthy baseline below.
## 3. Trustworthy baseline — current model on current test set (RE-EVALUATED)

Re-ran the existing FP32 ONNX model (`outputs/onnx/model_fp32.onnx`, class order verified against `model_fp32.onnx.meta.json`) over the full current test set (2,372 samples).

| Metric | Value | Target | Status |
|--------|-------|--------|--------|
| Accuracy | 0.4663 | ≥ 0.85 | FAILED |
| Macro-F1 | 0.1485 | ≥ 0.85 | FAILED |
| Weighted-F1 | 0.4431 | ≥ 0.85 | FAILED |
| Macro-precision | 0.1369 | — | — |
| Macro-recall | 0.1795 | — | — |

### Per-class performance (test set, support shown)

| Class | Support | Precision | Recall | F1 |
|-------|---------|-----------|--------|-----|
| car | 1,446 | 0.642 | 0.683 | 0.662 |
| human | 102 | 0.103 | 0.373 | 0.162 |
| truck | 206 | 0.177 | 0.194 | 0.185 |
| van | 220 | 0.173 | 0.186 | 0.179 |
| motorbike | 48 | 0.000 | 0.000 | 0.000 |
| bicycle | 123 | 0.000 | 0.000 | 0.000 |
| bus | 81 | 0.000 | 0.000 | 0.000 |
| trailer | 146 | 0.000 | 0.000 | 0.000 |

**Classes with zero support in test: none** (current data). Classes with F1 = 0: **motorbike, bicycle, bus, trailer** (4 of 8 classes).

### Confusion structure

The model collapses toward predicting `car`: of 2,372 test samples, the off-diagonal mass is dominated by non-car true classes being predicted as `car` (e.g. human 63→car, truck 109→car, van 133→car, motorbike 34→car, bicycle 87→car, bus 32→car, trailer 92→car). `car` itself is confused with van (104), truck (100), human (253 true→car).
## 4. Investigated dataset discrepancies (Phase A questions)

| Question | Finding |
|----------|---------|
| Dataset download incomplete? | On-disk `data/processed` is self-consistent (manifest checksums verify, `verify_processed.ok=True`). It is an 8,543-crop real subset, not the full 32,823-frame / 132,034-instance corpus. The full corpus frames were never available (per README / IMPLEMENTATION_PROGRESS). |
| Annotations belong to expected AU-AIR version? | Class order `human, car, truck, van, motorbike, bicycle, bus, trailer` matches both the manifest and `model_fp32.onnx.meta.json`. Class mapping is consistent between model and data. |
| Images and annotations correspond? | `prepare_auair.py` validates image existence, annotation dimension vs actual image size, and box geometry; preparation raised no errors. `verify_processed.ok=True`. |
| Sufficient samples? | Test: 2,372 samples, all 8 classes represented. Train: 4,827, all 8 classes. Val: 1,344, all 8 classes. Sufficient for training but minority classes (motorbike 183 train, bus 120 train) are thin. |
| Model output / metric implementation correct? | `classification_metrics` uses zero_division=0 convention; per-class F1 = 0 for motorbike/bicycle/bus/trailer reflects zero true positives, not a metric artifact. Confusion matrix rows=true, cols=pred verified. |
| Confusion matrix class ordering? | Order `human, car, truck, van, motorbike, bicycle, bus, trailer` matches manifest, model meta, and per-class dict keys consistently. |
| Test set independent/representative? | Group-aware video split (verified by notebook 03 leakage checks). Independent of train/val. Representative of the available subset, but small-sample for minority classes. |
| Stored metrics correspond to current model/config? | **No.** Saved `evaluation_clear.json` (100 samples, motorbike=0) and `train_report.json` (31-sample val) are stale artifacts from an older 80-image subset. The current model on current data gives accuracy 0.4663 / macro-F1 0.1485. Baseline artifacts must be regenerated. |
## 5. Root-cause diagnosis (why baseline is far below targets)

1. **Extreme class imbalance:** car is ~61% of test data. The model learns to predict `car` for most inputs.
2. **Minority classes collapse to F1 = 0:** motorbike, bicycle, bus, trailer receive essentially no correct predictions — the model never learns them.
3. **Macro-F1 (0.1485) is the honest headline:** weighted-F1 (0.4431) is inflated by the majority `car` class and hides rare-class failure.
4. **The accuracy target (≥0.85) cannot be reached by majority-class prediction:** even perfect `car` recall yields only ~0.61 accuracy.
## 6. Baseline conclusion

The current model is a **weak, imbalanced baseline** far from all targets:
- Accuracy 0.4663 ≪ 0.85
- Macro-F1 0.1485 ≪ 0.85
- 4 of 8 classes at F1 = 0

Phase B (data engineering: imbalance handling, sampling, loss weighting) and Phase C (architecture/training experiments) are required before any target can be approached. The baseline is marked **FAILED** against all acceptance targets; optimization work begins from here with controlled experiments recorded against this baseline.
## 7. Key findings for Phase B-F

- **All 8 classes are present in the current test set** (unlike stale artifacts suggested motorbike=0)
- **Test set has 2,372 samples** across 8 classes with extreme imbalance
- **4 classes (motorbike, bicycle, bus, trailer) have F1 = 0** due to model bias toward `car`
- **Group-aware video split** ensures no temporal leakage between train/val/test
- **Class order is consistent** across manifest, model, and metrics
- **Current baseline metrics:** accuracy 0.4663, macro-F1 0.1485, weighted-F1 0.4431
- **Primary bottleneck:** class imbalance + model bias toward majority class
- **Minimum next steps:** class-balanced sampling, weighted loss, architecture improvements, targeted augmentation for minority classes