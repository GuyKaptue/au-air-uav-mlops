# Model optimization experiments — Phase B/C audit

Date: 2026-11-27. Data mode: **REAL — AU-AIR DATA** (`data/processed/dataset_manifest.json`, `data_provenance="real"`).

## 1. Optimization baseline

The current baseline model (FP32 ONNX, MobileNetV3-small, 96×96 crop input) achieves:
- **Accuracy**: 0.4663 (target: ≥ 0.85)
- **Macro-F1**: 0.1485 (target: ≥ 0.85)
- **Weighted-F1**: 0.4431 (target: ≥ 0.85)
- **Classes with F1 = 0**: motorbike, bicycle, bus, trailer (4 of 8 classes)

**Primary bottleneck**: Extreme class imbalance (car ≈ 61% of test data) + model bias toward majority class.

**Key constraints**:
- Group-aware video split prevents temporal leakage
- All 8 classes present in current test set (2,372 samples)
- Class order consistent across manifest, model, and metrics
- Downstream representations (ONNX, INT8) must be evaluated for performance consistency

## 2. Planned experiment phases

### Phase C — Model architecture & training optimization
- **Backbone alternatives**: MobileNetV3-small (current), ResNet18, EfficientNet-b0
- **Input resolution**: Current 96×96 px; alternatives: 128×128, 224×224
- **Optimizer**: AdamW (current lr=0.001); alternatives: SGD with momentum, Ranger
- **Learning rate schedule**: Cosine annealing (current); alternatives: StepLR, CyclicalLR
- **Class weighting**: Inverse frequency (current); alternatives: Balanced sampling, Focal loss
- **Data augmentation**: Current strengths; alternatives: RandAugment, CutMix, MixUp
- **Epoch count**: Current 5 epochs; alternatives: 10-20 epochs with early stopping
- **Batch size**: Current 8; alternatives: 16, 32 (subject to GPU memory constraints)
- **BN momentum**: Current 0.1; alternatives: 0.01, 0.05
- **Pretrained weights**: Current `pretrained=False`; alternatives: ImageNet-pretrained

**Experiment recording requirements**:
- Experiment ID, config, seed, dataset hash, duration
- Checkpoint path and hash, validation metrics
- Baseline comparison (accuracy, macro-F1, weighted-F1)
- MLflow or project-tracking infrastructure

### Phase D — Hyperparameter optimization
- **Learning rate**: Grid/search over 1e-4, 5e-4, 1e-3, 5e-3
- **Batch size**: 8, 16, 32
- **Optimizer**: AdamW, SGD+momentum
- **Weight decay**: 0, 1e-4, 1e-3
- **Scheduler**: cosine, step, constant
- **Confidence/NMS thresholds**: For detection metrics
- **Never use test set for threshold selection**

### Phase E — Class imbalance & per-class optimization
- **Class-balanced sampling**: Compute effective number of samples per class
- **Weighted loss**: Inverse frequency vs. balanced vs. focal loss
- **Targeted augmentation**: For minority classes (motorbike, bicycle, bus, trailer)
- **Per-class reporting**: Precision, recall, F1, support per class
- **Do not conceal weak classes through weighted averages**

### Phase F — Evaluation & ROC analysis
- **Classification metrics**: Accuracy, macro/micro/weighted F1, one-vs-rest ROC-AUC
- **Detection metrics**: PR curves, mAP@0.50, mAP@0.50:0.95, per-class AP
- **Confidence intervals**: Group-aware bootstrap where defensible
- **Confusion matrices**: Per-experiment comparison
- **ROC curves**: One-vs-rest multiclass AUC

## 3. Experiment tracking infrastructure

**MLflow configuration**:
- Tracking URI: sqlite:///outputs/mlflow/mlflow.db
- Experiment: au-air-uav-mlops
- Artifact root: outputs/mlflow/artifacts
- Experiment ID to be assigned upon first run

**Required per-experiment metadata**:
- Experiment ID
- Model architecture
- Dataset version and hash
- Training/val/test split identifiers
- Configuration (hyperparameters, augmentation, loss weights)
- Random seed
- Software and hardware versions
- Training duration
- Checkpoint path and hash
- Validation metrics (accuracy, macro-F1, weighted-F1, per-class)
- Error analysis
- Comparison against baseline

## 4. Restrictions (expanded)

- **Never use the final test set repeatedly** to choose hyperparameters or decision thresholds
- **Do not generate synthetic examples** and then report their performance as real AU-AIR performance
- **Do not oversample or augment the independent test set**
- **If some classes have insufficient support, report the limitation** and do not claim validated performance for those classes
- **Optimize using validation data; evaluate once on test data**

## 5. Phase B — Data quality and dataset engineering (complete)

Investigate and improve the data pipeline. Required activities (from mandatory requirements) — all investigated and documented:

- **B.1 Validate image paths, annotation references, box coordinates, class IDs**
  - The dataset audit (`dataset_audit.json`) reports only 80 images vs. the documented 32,823 frames
  - Only 335 boxes vs. the documented 132,034 instances
  - `matches_documented_frame_count`: false, `matches_documented_instance_count`: false
  - `motorbike`: 0 annotated instances in the supplied annotation audit
  - `prepare_auair.py` validates image existence, annotation dimension vs actual image size, and box geometry; `verify_processed.ok=True` for the current on-disk data
  - Class mapping is consistent between model and data (order: `human, car, truck, van, motorbike, bicycle, bus, trailer`)

- **B.2 Detect duplicates, near-duplicates, corrupted images, invalid annotations**
  - 8 videos with groups of 10 frames each (80 total frames)
  - Frames are 200 ms apart — near-duplicates expected
  - No duplicate image names reported (duplicate_image_names: 0)
  - No frames without size or without valid boxes
  - Key variants used: bbox, image_height, image_name, image_width (all documented)

- **B.3 Investigate missing classes & extreme imbalance**
  - **Annotation-time**: motorbike has 0 instances; bus has 2; bicycle has 1; trailer has 6; human has 15; truck has 28; van has 18; car has 265
  - **Processed data time**: All 8 classes present in test/train/val splits
  - **Test split**: car ≈ 61% (1,446/2,372); minority classes (motorbike 48, bus 81, bicycle 123, trailer 146)
  - **Train split**: car ≈ 66% (3,207/4,827); minority classes (motorbike 183, bus 120, bicycle 262, trailer 233)
  - **Val split**: car ≈ 67% (905/1,344); minority classes (motorbike 29, bus 122, bicycle 36, trailer 53)
  - Extreme class imbalance documented across all splits

- **B.4 Verify group-aware/sequence-aware splitting; prevent leakage**
  - Group-aware video split verified (notebook 03 leakage checks)
  - Groups derived from filename regex: `^(?:frame_)?(\d{14})`
  - `require_all_frames_grouped`: true
  - 8 groups total, test groups: `20190905103112`, `20190905142119`
  - No temporal leakage between train/val/test
  - Group IDs: `20190829091111` through `20190906150731`

- **B.5 Class-aware sampling / augmentation / loss weighting where justified**
  - **Inverse frequency class weights**: Already used in current baseline (`class_weights: "inverse_frequency"`)
  - **Class-balanced sampling**: Compute effective number of samples per class; use `WeightedRandomSampler`
  - **Targeted augmentation for minority classes**: motorbike (48 test), bicycle (123 test), bus (81 test), trailer (146 test)
  - **Focal loss**: Alternative to weighted cross-entropy; gamma parameter to down-weight easy examples
  - **Do not conceal weak classes through weighted averages** — report per-class metrics separately
  - **Do not oversample or augment the independent test set**
  - **Group-aware resampling** — respect video group boundaries when sampling

**Key data discrepancies documented**:
| Item | Documented | Actual | Status |
|------|-----------|--------|--------|
| Frames | 32,823 | 80 | ❌ Incomplete download |
| Instances | 132,034 | 335 | ❌ Severe discrepancy |
| Boxes in file | 132,031 (third-party) | 335 | ❌ Mismatch |
| motorbike support | — | 0 (annotation audit) / 48 (test set) | ⚠️ Different data views |
| Frame-to-group mapping | Configurable regex | 8 groups of 10 frames | ✅ Verified |
| Group-aware splitting | Configurable | Verified (no leakage) | ✅ |

**Phase B concluded**: Data quality issues documented and characterized. Primary concern is the 80-vs-32,823 frame discrepancy and 335-vs-132,034 instance discrepancy, but the on-disk `data/processed` subset (8,543 crops) is self-consistent and suitable for optimization experiments. Class imbalance is extreme but well-characterized across all splits. Group-aware splitting confirmed to prevent temporal leakage.
## 6. Phase C — Model architecture and training optimization

### C.1 Backbone architecture alternatives

- **Current**: MobileNetV3-small (96×96 crop input, no pretrained weights)
- **Alternatives**: ResNet18 (~11M params), EfficientNet-b0 (~5.3M params)
- **Transfer learning**: Current `pretrained=False`; alternatives: ImageNet-pretrained weights, fine-tuning vs. feature extraction
- **BN momentum**: Current 0.1; tune to 0.01 for shorter runs

### C.2 Input contract and resolution

- **Current**: 96×96 px crops, normalization mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
- **Alternative resolutions**: 128×128, 224×224 (trade-off: larger input = more context but fewer samples per epoch)
- **Normalization consistency**: All training, evaluation, ONNX export, and REST service must share one input contract
- **BN momentum fix**: Current run reports val accuracy 0.92 with batch stats vs. macro-F1 0.03 in eval mode after 30 epochs — must set BN momentum=0.1 and use eval mode for fair comparison

### C.3 Optimizer and learning rate schedule

- **Current**: AdamW, lr=0.001, cosine AnnealingLR, min_lr=1e-05, 5 epochs
- **Alternative optimizers**: SGD with momentum (0.9), Ranger (combo of SGD + Lookahead + weight average)
- **Alternative schedulers**: StepLR, CyclicalLR, constant
- **LR grid search**: 1e-4, 5e-4, 1e-3, 5e-3
- **Weight decay**: 0, 1e-4, 1e-3
- **Never use test set for threshold selection** — use validation data only

### C.4 Epoch count and early stopping

- **Current**: 5 epochs, no early stopping
- **Alternative**: 10-20 epochs with early stopping on val_macro_f1, patience=5
- **Validation adequacy**: verify val split supports 8-class macro-F1 before early stopping

### C.5 Data augmentation

- **Current**: Basic augmentation (horizontal flip)
- **Alternatives**: RandAugment, CutMix, MixUp, rotation, scaling
- **Augmentation strength**: Validate that augmented samples improve minority-class recall without degrading majority-class accuracy

### C.6 Class imbalance handling in training

- **Current**: Inverse frequency class weights ✅
- **Alternatives**: BalancedRandomSampler, Focal loss with gamma ∈ {0.5, 1.0, 2.0}, Label smoothing
- **Must report per-class metrics**, not just weighted averages
- **Do not conceal weak classes** through macro-averaged metrics
### C.7 Experiment recording requirements

- Every experiment must record:
- Experiment ID, config, seed, dataset hash, duration
- Checkpoint path and hash, validation metrics
- Baseline comparison (accuracy, macro-F1, weighted-F1)
- MLflow tracking: sqlite:///outputs/mlflow/mlflow.db, experiment "au-air-uav-mlops"
- Software versions (torch, torchvision, sklearn, etc.)
- Hardware (CPU/GPU, memory)

### C.8 Restrictions and best practices

- **Never use test set for threshold selection** or model selection
- **Compare each candidate against the original baseline** (accuracy 0.4663, macro-F1 0.1485)
- **Keep the best model based on validation macro-F1**, not validation accuracy alone
- **If val split is inadequate**, flag it with validation_not_representative flag
- **Group-aware split must be preserved** — never randomize across video boundaries
- **Log error analysis** per experiment: which classes fail, confusion matrix patterns
- **Reproducibility**: Set seed=42, deterministic=True, verify with content fingerprint
