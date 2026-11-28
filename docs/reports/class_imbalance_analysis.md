# Class imbalance analysis — Phase E audit

Date: 2026-11-27. Data mode: **REAL — AU-AIR DATA** (`data/processed/dataset_manifest.json`, `data_provenance="real"`).

## 1. Training support per class

| Class | Train Support | Val Support | Test Support |
|-------|--------------|------------|-------------|
| car | 3,207 | 905 | 1,446 |
| human | 264 | 36 | 102 |
| truck | 282 | 81 | 206 |
| van | 276 | 82 | 220 |
| motorbike | 183 | 29 | 48 |
| bicycle | 262 | 36 | 123 |
| bus | 120 | 122 | 81 |
| trailer | 233 | 53 | 146 |

## 2. Per-class performance (test set)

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

## 3. Imbalance ratios

- **Training**: car/human = 3,207/264 ≈ 12.15×
- **Validation**: car/human = 905/36 ≈ 25.14×
- **Test**: car/human = 1,446/102 ≈ 14.18×

**Overall test imbalance**: car = 1,446/2,372 ≈ 60.96% of test set

## 4. Root causes of class collapse

- **motorbike, bicycle, bus, trailer**: F1 = 0 because the model learns to predict `car` for most inputs. These classes have significantly fewer training samples and the model never learns their distinguishing features.
- **human**: F1 = 0.162 (low but non-zero) — human has moderate support (102 test) but the model struggles to distinguish it from other classes.
- **truck, van**: F1 ≈ 0.18-0.185 — moderate support (206, 220 test) but still confused with `car`.

## 5. Investigated mitigation strategies (from codebase)

- **Inverse frequency class weights**: Used in training (`class_weights: "inverse_frequency"`), computed from training labels
- **Group-aware split**: Ensures no video leakage between train/val/test (`group_by_video` strategy with regex `^(?:frame_)?(\d{14})`)
- **Current baseline**: 5 epochs, AdamW optimizer, cosine LR schedule, batch size 8

## 6. Recommended mitigation strategies

### Phase E — Class imbalance handling

1. **Class-balanced sampling**:
   - Compute effective number of samples per class
   - Use `WeightedRandomSampler` with class-dependent probabilities
   - Alternatively, `BalancedBatchSampler` to ensure each batch has representation from all classes

2. **Weighted classification loss**:
   - Already using inverse frequency weights in current baseline
   - Alternative: focal loss with gamma parameter to down-weight easy examples
   - Alternative: balanced cross-entropy with `weight` parameter

3. **Targeted augmentation for minority classes**:
   - Increase augmentation strength for minority classes
   - Geometric transformations specifically for small/rare objects
   - Color jitter and lighting augmentation for classes with limited lighting conditions

4. **Resolution optimization**:
   - Current crop size: 96×96 px
   - Alternative: Larger crops (128×128 or 224×224) to capture more context
   - Alternative: Multi-scale testing ( evaluate at multiple scales and average predictions)

5. **Architecture improvements**:
   - Current: MobileNetV3-small
   - Alternatives: ResNet18, EfficientNet-b0 (with greater capacity for learning rare classes)
   - Alternative: Focal loss + deeper architecture

### Phase F — Evaluation

Report per-class:
- Precision, recall, F1, support
- False positive rate per class
- False negative rate per class
- ROC-AUC per class (one-vs-rest)

Do not conceal weak classes through macro-averaged metrics that dominate with majority class performance.

## 7. Data quality findings

- **All 8 classes present** in current test set (unlike stale artifacts suggesting motorbike=0)
- **Test set**: 2,372 samples across 8 classes
- **Extreme imbalance**: car ≈ 61% of test set
- **4 classes with F1 = 0**: motorbike, bicycle, bus, trailer
- **Group-aware split** prevents temporal leakage
- **Class support is adequate** for training (all classes have ≥ 29 train samples)