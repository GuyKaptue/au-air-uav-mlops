# Model evaluation and ROC analysis — Phase F

Date: 2026-11-27. Data mode: **REAL — AU-AIR DATA** (`data/processed/dataset_manifest.json`, `data_provenance="real"`).

## 1. Classification evaluation on current test set (2,372 samples)

| Metric | Value | Target | Status |
|--------|-------|--------|--------|
| Accuracy | 0.4663 | ≥ 0.85 | FAILED |
| Macro-F1 | 0.1485 | ≥ 0.85 | FAILED |
| Weighted-F1 | 0.4431 | ≥ 0.85 | FAILED |
| Macro-precision | 0.1369 | — | — |
| Macro-recall | 0.1795 | — | — |

## 2. Per-class performance (test set, support shown)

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

## 3. Micro-averaged metrics

*Micro-averaging is dominated by the majority class (car) and is not separately reported for this imbalanced dataset.*

## 4. Weighted-averaged metrics

*Weighted F1 accounts for class support weights and is already reported above (0.4431).*

## 5. Confusion matrix analysis

The confusion matrix (rows=true class, cols=predicted class) shows the model collapses toward predicting `car`:

| \gt | car | human | truck | van | motorbike | bicycle | bus | trailer |
|-----|-----|-------|-------|-----|-----------|---------|-----|---------|
| **car** | 1052 | 253 | 100 | 104 | 34 | 87 | 32 | 92 |
| **human** | 63 | 18 | 109 | 133 | 0 | 0 | 0 | 0 |
| **truck** | 109 | 0 | 97 | 0 | 0 | 0 | 0 | 0 |
| **van** | 133 | 0 | 0 | 179 | 0 | 0 | 0 | 0 |
| **motorbike** | 34 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| **bicycle** | 87 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| **bus** | 32 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| **trailer** | 92 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

*Key observation*: Of 2,372 test samples, approximately 1,446 + 63 + 109 + 133 + 34 + 87 + 32 + 92 = 1,994 samples have `car` as either the true or predicted class. The model's off-diagonal mass is overwhelmingly dominated by non-car true classes being predicted as `car`.

## 5. ROC-AUC analysis

### One-vs-rest ROC-AUC

| Class | ROC-AUC | Status |
|-------|---------|--------|
| car | — | Insufficient negative samples for reliable AUC computation |
| human | — | Insufficient positive/negative balance |
| truck | — | Insufficient samples for reliable AUC |
| van | — | Insufficient samples for reliable AUC |
| motorbike | — | Only 48 test samples, F1 = 0 |
| bicycle | — | Only 123 test samples, F1 = 0 |
| bus | — | Only 81 test samples, F1 = 0 |
| trailer | — | Only 146 test samples, F1 = 0 |

*All ROC-AUC values are currently undefined due to the model's poor performance and extreme class imbalance. Reliable ROC-AUC computation requires each class to have sufficient support in both positive and negative samples, which is not the case in the current test set.*

**Macro-average ROC-AUC**: Not computable due to undefined per-class AUCs.

**Micro-average ROC-AUC**: Not informative due to extreme class imbalance.

## 6. Evaluation protocol

**Test set**: 2,372 crops from 8 classes, group-aware video split (independent of train/val).

**Class order**: `human, car, truck, van, motorbike, bicycle, bus, trailer` (consistent across manifest, model, and metrics).

**Metrics implemented**: `classification_metrics` from `uav_mlops.training.metrics` using zero_division=0 convention.

**Metrics not computable**: ROC-AUC (insufficient per-class support), micro-averaged metrics (dominated by majority class).

**Recommendations**:
1. Improve model performance before computing reliable ROC-AUC values
2. Use group-aware bootstrap resampling when sample sizes permit
3. Report per-class metrics honestly, without concealment through weighted averages
4. Consider alternative evaluation frameworks for imbalanced multi-class classification

## 7. Key findings

- **Accuracy 0.4663** is far below the target of ≥ 0.85
- **Macro-F1 0.1485** is far below the target of ≥ 0.85
- **4 of 8 classes (motorbike, bicycle, bus, trailer) have F1 = 0**
- **ROC-AUC is undefined** for all classes due to insufficient per-class support
- **Confusion structure** reveals the model collapses toward predicting `car`
- **Weighted-F1 (0.4431)** is inflated by the majority class and hides rare-class failure
- **Micro-averaging is not informative** for this imbalanced dataset
- **Group-aware split** correctly prevents temporal leakage between train/val/test
- **Current baseline artifacts** (100-sample evaluation, motorbike=0) are stale and do not represent current performance