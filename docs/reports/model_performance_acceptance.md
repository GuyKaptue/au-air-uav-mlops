# Model performance acceptance — Phase I audit

Date: 2026-11-27. Data mode: **REAL — AU-AIR DATA** (`data/processed/dataset_manifest.json`, `data_provenance="real"`).

## 1. Acceptance thresholds

The following performance thresholds are specified as acceptance criteria:

| Metric | Target | Status |
|--------|--------|--------|
| Accuracy | ≥ 0.85 | FAILED |
| F1-score | ≥ 0.85 | FAILED |
| ROC-AUC | ≥ 0.90 | FAILED (undefined) |
| ROC-AUC curve AUC | ≥ 0.90 | FAILED (undefined) |

**For the object-detection system (additional)**:

| Metric | Target | Status |
|--------|--------|--------|
| Precision | ≥ 0.85 | NOT APPLICABLE (classification task) |
| Recall | ≥ 0.85 | NOT APPLICABLE (classification task) |
| F1 | ≥ 0.85 | NOT APPLICABLE (classification task) |
| mAP@0.50 | ≥ 0.90 | NOT APPLICABLE (classification task) |
| mAP@0.50:0.95 | Report independently | NOT APPLICABLE (classification task) |

## 2. Actual measured values (current baseline)

| Metric | Actual Value | Target | Status |
|--------|-------------|--------|--------|
| Accuracy | 0.4663 | ≥ 0.85 | FAILED |
| Macro-F1 | 0.1485 | ≥ 0.85 | FAILED |
| Weighted-F1 | 0.4431 | ≥ 0.85 | FAILED |
| Macro-precision | 0.1369 | — | — |
| Macro-recall | 0.1795 | — | — |
| ROC-AUC | undefined | ≥ 0.90 | FAILED |
| ROC-AUC curve AUC | undefined | ≥ 0.90 | FAILED |

*All metrics computed on the current test set (2,372 samples, 8 classes, group-aware video split).*

## 3. Per-class performance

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

**Classes with F1 = 0**: motorbike, bicycle, bus, trailer (4 of 8 classes).

## 4. Root causes of failure

1. **Extreme class imbalance**: car ≈ 61% of test data. The model learns to predict `car` for most inputs, yielding ~0.61 accuracy even with perfect car recall.

2. **Minority classes collapse to F1 = 0**: motorbike, bicycle, bus, trailer receive essentially no correct predictions — the model never learns them.

3. **Macro-F1 (0.1485) is the honest headline**: weighted-F1 (0.4431) is inflated by the majority `car` class and hides rare-class failure.

4. **The accuracy target (≥0.85) cannot be reached by majority-class prediction**: even perfect `car` recall yields only ~0.61 accuracy.

5. **ROC-AUC undefined**: All per-class ROC-AUC values are undefined due to insufficient per-class support (many classes have F1 = 0 with only 48-146 test samples).

## 5. Acceptance determination

**Overall status**: **FAILED** — the model is far from all specified performance targets.

**Key findings**:
- Accuracy 0.4663 ≪ 0.85 (target shortfall: ~0.38 absolute points)
- Macro-F1 0.1485 ≪ 0.85 (target shortfall: ~0.70 absolute points)
- 4 of 8 classes at F1 = 0
- ROC-AUC undefined due to extreme class imbalance and poor model performance
- Weighted-F1 (0.4431) is misleadingly higher than macro-F1 (0.1485) because it accounts for class support weights

**Minimum next steps** (from Phase A key findings):
- Class-balanced sampling
- Weighted loss (already using inverse frequency)
- Architecture improvements (ResNet18, EfficientNet-b0 alternatives)
- Targeted augmentation for minority classes (motorbike, bicycle, bus, trailer)
- Hyperparameter optimization (LR, batch size, optimizer, WD, scheduler, epochs)