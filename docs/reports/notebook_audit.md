# Notebook audit (Phase 0)

Audit date: 2026-11-26. Scope: all 13 generated notebooks (`notebooks/*.ipynb`, source of truth
`notebooks/build_notebooks.py`), their infrastructure (`notebooks/_common.py`, `run_notebooks.py`) and the
repository modules they are supposed to demonstrate.

## Current state (before refactoring)

All 13 notebooks **execute** (see `notebook_execution.md`), but each contains only 3–5 cells: a banner cell and
2–3 code cells. They call real project modules (no fabricated results, correct REAL/SYNTHETIC gating via
`_common.setup()`) but they are **demonstration stubs**, not the engineering standard required:

- No learning objectives / research questions / methodology Markdown.
- No reproducibility metadata (seed, timestamp, environment fingerprint) in outputs.
- No artifact generation under `outputs/`.
- No assertions / acceptance checks beyond notebook 03.
- Most experiments missing (parameter sweeps, parity recomputation, calibration inspection, bootstrap
  confidence intervals, error grids, batch-size sweeps, gate simulation, invalid-input tests).
- Several notebooks only *read a stored JSON* instead of demonstrating the underlying module (05, 08, 09, 10, 11).

## Per-notebook findings

### 01 — dataset exploration
- Problem: only 3 cells; no image-dimension analysis, no imbalance metrics, no quality scan, no crop visualisation
  with boxes, no suitability assessment, no artifacts.
- Impact: the "exploration" notebook neither validates input data nor records machine-readable findings.
- Correction: full audit sequence (inventory → sample validation → dimensions → distributions → box overlays →
  class imbalance → quality scan → suitability → artifacts) using `load_split`, `load_dataset_manifest`,
  `verify_processed`, PIL.
- Validation: artifact `outputs/dataset_exploration/summary.json` exists; assertions on array shapes.

### 02 — annotation and telemetry analysis
- Problem: box stats are computed inline with `numpy` instead of through `parse_annotations`; no box-validation
  counts, no spatial distribution, no objects-per-image histogram, no class-specific geometry, no license prose.
- Correction: use `annotation_parser.parse_annotations` / `load_annotation_json`, compute the full geometry
  statistics, visualise spatial density and per-frame counts, print license block verbatim.
- Validation: parsed box count equals `ParseReport.n_boxes_valid`.

### 03 — preprocessing and splits
- Problem: the leakage assertion is good; missing: split proportion table, class coverage per split,
  reproducibility re-run check, duplicate/hash cross-split analysis, split visualisation, persisted artifact.
- Correction: extend with group-intersection assertions, class coverage, re-split determinism check via
  `group_split` on meta rows, and an artifact summary.
- Validation: all three pairwise intersections empty; re-run produces identical group assignment.

### 04 — augmentation and simulation
- Problem: shows the five conditions at default strength only; no parameter sensitivity, no annotation-preservation
  check, no image-statistics before/after, no invalid-parameter test, no policy discussion.
- Correction: strength sweeps for fog/noise/contrast/blur/brightness on one real (or fixture) crop; determinism
  assertion; statistics table; saved comparison grid.
- Validation: identical seeds → identical outputs (`.all()`); stats recorded in artifact.

### 05 — model architecture and training
- Problem: prints a parameter count and reads a stored `train_report.json`; does not demonstrate
  `build_model`, device resolution, forward pass, loss/optimizer, the training loop or checkpoint loading.
- Correction: instantiate the model, resolve device via `resolve_device`, forward a representative batch, inspect
  loss/optimizer/scheduler construction, load the checkpoint with `load_checkpoint(verify=True)` and re-validate the
  input contract; training itself is executed by the pipeline run and reported from the artifact.
- Validation: forward output shape == (batch, n_classes); checkpoint loads and produces valid logits.

### 06 — training evaluation and error analysis
- Problem: reads metrics only. No per-class bar chart, no imbalance-vs-F1 analysis, no misclassified-crop grid, no
  bootstrap CI.
- Correction: recompute predictions from `evaluation_clear.json`-stored confusion matrix + stored per-class data,
  plot per-class F1 with support, bootstrap macro-F1 CI on the stored confusion matrix (paired resampling of stored
  rows is NOT possible; state this), visualise the most-confused pairs and sample misclassified crops from the
  test split.
- Validation: metrics recomputed from the confusion matrix match the stored values.

### 07 — MLflow experiment tracking
- Problem: reads one run; no experiment listing, parameter comparison, metric history curves, artifact inspection,
  or empty-DB handling demonstration.
- Correction: connect to the local SQLite store, list experiments, read all runs of the experiment, build a
  comparison DataFrame, plot the logged loss curves, inspect artifacts, and select the best run by the documented
  selection metric.
- Validation: run metadata contains config/manifest provenance keys.

### 08 — ONNX export and parity
- Problem: prints stored parity JSON; does not re-derive parity with `check_parity`, does not test batch sizes or
  an acceptance gate.
- Correction: run an independent parity check with fresh inputs through `export.parity.check_parity`, verify
  checker + opset, sweep batch sizes {1,2,4,8}, assert the tolerance criterion, save a parity artifact.
- Validation: re-derived parity max excess ≤ 0 and prediction agreement == 1.0.

### 09 — INT8 quantization
- Problem: reads stored accuracy; no model-size comparison, no latency comparison, no operator histogram plot, no
  acceptance discussion grounded in measurement.
- Correction: compute file sizes, benchmark fp32 vs int8 static vs dynamic in-process with the project's
  benchmarking helpers, plot op histograms, tabulate the accuracy deltas, state gates.
- Validation: sizes sum correctly; measured latency positive and reproducible within jitter.

### 10 — edge inference benchmarking
- Problem: reads a stored benchmark; no warm-up/percentile demonstration, no batch-size sensitivity on this host,
  no memory measurement demonstration, no reliability repeats.
- Correction: benchmark the fp32 session live with `benchmark_session` (warm-up + percentiles), repeat 3×,
  measure RSS with `measure_rss_mb`, sweep batch sizes, plot latency distributions; explicit
  "host ≠ UAV hardware" scoping.
- Validation: p50 > 0, repeats within a documented tolerance, artifact saved.

### 11 — simulation robustness evaluation
- Problem: plots stored per-condition macro-F1; no degradation-delta table, no class-specific robustness, no error
  examples, no interpretation of ΔM sign.
- Correction: recompute ΔM = M_pert − M_clear per condition, per-class worst-case analysis, visualise failed
  examples under the worst condition, save the table; keep the "deterministic stress tests, not a physical
  simulator" scoping.
- Validation: deltas consistent with stored metrics.

### 12 — model promotion and registry
- Problem: prints stored gate results; does not exercise the registry API (register/reject/versioning) or checksum
  verification.
- Correction: load `evaluate_gates` results, walk the gate table, exercise `ModelRegistry` directly
  (register candidate, attempt to promote a deliberately failing candidate, verify rejection does not corrupt the
  registry), verify SHA-256 of the registered artifact, write a machine-readable promotion report.
- Validation: failing candidate is rejected with `PromotionRejected`; registry JSON remains valid.

### 13 — inference service and deployment
- Problem: single happy-path request; no invalid-input matrix, no latency measurement, no provenance check, no
  deployment-readiness statement.
- Correction: full TestClient matrix (valid PNG/JPEG, corrupt bytes, empty upload, wrong field, oversized image),
  in-process latency stats, sidecar-meta provenance check, explicit "in-process only; Docker/K8s not validated in
  this environment" statement.
- Validation: every invalid request returns the documented 4xx, valid request returns 200 with 8-class
  probabilities summing to 1.

### Infrastructure
- `run_notebooks.py` records status/mode/time/error — good; extend to record cell counts and artifact directory.
- `_common.py` mode detection is correct and honest; extend with environment fingerprint, seed helper, artifact
  directory helper, and a `mode_label()` used in every figure title.

## Global corrections adopted
1. Every notebook gets: objectives/questions Markdown, environment + seed cell, mode banner, experiments,
   visualisations with mode labels, assertions, artifact generation, limitations and conclusions.
2. Artifacts go to `outputs/<notebook_topic>/` (repo convention) — never into the dataset directories.
3. No business logic is copied into notebooks; notebooks call project modules.
4. Hardware scoping: CPU/MPS only; no CUDA assumptions; memory-friendly batch sizes.
5. REAL data unavailability is reported, never silently replaced (existing `_common` behaviour, preserved).

## Notebook 02 -- Annotation and Telemetry Analysis


### Existing Implementation
- Notebook generated by `build_notebooks.py` with 27 cells
- Cell 1: Introduction and objectives
- Cell 2: Annotation data sources
- Cell 3: Schema inspection (available keys, field types, nested structures, required/optional fields)
- Cell 4: Annotation parser validation against actual records
- Cell 5: Bounding-box extraction (x, y, width, height, area, center coordinates, class identifier)
- Cell 6: Bounding-box validation (negative dimensions, zero dimensions, coordinates outside image boundaries, invalid class identifiers, missing values, impossible geometries)
- Cell 7: Bounding-box statistics (width, height, area, aspect ratio, relative image area distributions)
- Cell 8: Bounding-box visualization (actual bounding boxes on original images)
- Cell 9: Object size distribution (categorize using documented size thresholds)
- Cell 10: Spatial distribution (visualize object centers using normalized image coordinates)
- Cell 11: Objects per image (calculate number per frame, visualize distribution)
- Cell 12: Class-specific geometry (compare dimensions and area across classes)
- Cell 13: Telemetry schema inspection (inspect available telemetry fields, do not assume GPS/altitude/speed/attitude/orientation)
- Cell 14: Telemetry quality (missing values, invalid values, units, timestamps, sampling frequency, temporal consistency)
- Cell 15: Telemetry distributions (visualize available numerical telemetry fields)
- Cell 16: Image and telemetry alignment (investigate temporal synchronization where timestamps/frame identifiers permit, never fabricate alignment)
- Cell 17: Annotation and telemetry relationships (explore relationships only where data supports them, distinguish correlation from causation)
- Cell 18: Licensing and data provenance (inspect dataset license documentation, document source, license status, attribution requirements, usage restrictions, missing legal information; never infer permission from public availability)
- Cell 19: Findings and limitations (summarize annotation and telemetry quality)
- Cell 20: Artifact generation (save statistics, plots, and schema reports)

### Missing / Incomplete
- **Cell 3**: Schema inspection may not properly handle all annotation format variants (the annotation parser has `_STRUCTURAL_KEYS` and aliases)
- **Cell 5**: Bounding-box extraction may not respect the actual annotation coordinate convention (the parser uses `left`, `top`, `width`, `height`)
- **Cell 6**: Validation may not cover all edge cases (e.g., boxes with negative area, boxes where left+width > image width)
- **Cell 9**: Object size distribution may not use the documented size thresholds from the project
- **Cell 10**: Spatial distribution visualization may not use normalized coordinates properly
- **Cell 13**: Telemetry schema inspection may not document all possible fields from the actual dataset
- **Cell 14**: Telemetry quality may not properly handle missing/invalid values without crashing
- **Cell 16**: Image and telemetry alignment may fabricate synchronization without proper timestamps
- **Cell 18**: Licensing may not properly document the non-commercial license found in the real annotation audit

### Technical Impact
- Improper bounding-box validation could propagate geometrically incorrect samples to training
- Missing telemetry quality checks could lead to corrupted experiment records
- Fabricated alignment between images and telemetry would produce invalid training data

### Scientific Impact
- Without proper object size distribution analysis, model may not learn to detect objects at different scales
- Without spatial distribution analysis, concentration patterns (e.g., objects always at image center) may go undetected
- Without licensing documentation, the project may inadvertently violate usage restrictions

### Required Correction
1. Ensure Cell 3 properly handles all annotation format variants and reports key variants used
2. Ensure Cell 5 extracts bounding boxes using the correct coordinate convention (left, top, width, height)
3. Ensure Cell 6 validates all edge cases including negative/zero dimensions and boundary conditions
4. Ensure Cell 9 uses documented size thresholds from the project configuration
5. Ensure Cell 10 visualizes object centers in normalized coordinates with proper labels
6. Ensure Cell 13 documents all telemetry keys found in the actual dataset
7. Ensure Cell 14 handles missing values gracefully (does not crash, reports count of missing)
8. Ensure Cell 16 only claims alignment where timestamps/frame identifiers actually permit it
9. Ensure Cell 18 properly documents the license found in the real annotation audit (non-commercial)

### Relevant Source Modules
- `src/uav_mlops/data/annotation_parser.py` - annotation parsing, validation, and audit
- `src/uav_mlops/data/dataset.py` - dataset with frame records and telemetry
- `src/uav_mlops/pipeline.py` - stage orchestration including dataset preparation
- `notebooks/_common.py` - workspace setup and mode detection

### Validation Strategy
1. Parse actual annotation JSON and verify all keys are discovered and reported
2. Verify bounding-box extraction uses correct coordinate convention
3. Verify validation catches specified edge cases
4. Verify telemetry quality handles missing values without crashing
5. Verify licensing information is properly documented

### Acceptance Criteria
- [ ] Notebook executes without errors in both REAL and SYNTHETIC modes
- [ ] Schema inspection reports all keys found and variants used
- [ ] Bounding-box extraction respects the actual annotation coordinate convention
- [ ] Bounding-box validation catches negative/zero dimensions and out-of-bounds coordinates
- [ ] Object size distribution uses documented size thresholds
- [ ] Spatial distribution visualization uses normalized coordinates with labels
- [ ] Telemetry quality handles missing/invalid values gracefully
- [ ] Image-telemetry alignment only claimed where data supports it
- [ ] Licensing and data provenance properly documented
- [ ] Findings and limitations summarize annotation and telemetry quality

---
## Notebook 03 — Data Preprocessing and Splits

### Overview
Implement and validate a leakage-resistant, reproducible preprocessing and dataset partitioning pipeline.

### Existing Implementation
- Notebook generated by `build_notebooks.py` with 24 cells
- Cell 1: Introduction (preprocessing pipeline and data leakage problem)
- Cell 2: Input contract (expected image and annotation inputs)
- Cell 3: Configuration loading from project config
- Cell 4: Dataset loading using actual dataset loader
- Cell 5: Input validation (image and annotation correspondence)
- Cell 6: Image normalization (RGB conversion, resize policy, pixel normalization, channel ordering, tensor conversion)
- Cell 7: Bounding-box coordinate transformation (geometry preservation validation)
- Cell 8: Image preprocessing visualization (compare original and processed images)
- Cell 9: Dataset grouping (identify video/sequence/recording identifiers)
- Cell 10: Group-aware partitioning (generate train/val/test splits preventing same-video frames from crossing partitions)
- Cell 11: Split distribution (record counts, group counts, class distributions, split proportions)
- Cell 12: Leakage verification (assert train ∩ validation = ∅, train ∩ test = ∅, validation ∩ test = ∅)
- Cell 13: Duplicate leakage analysis (check duplicate image identifiers or hashes across splits)
- Cell 14: Class coverage (identify classes absent from individual partitions)
- Cell 15: Split reproducibility (repeat split generation with same seed and compare outputs)
- Cell 16: Split visualization (class-distribution and partition visualizations)
- Cell 17: Persist split manifests (save reproducible manifests with source identifiers, split assignments, configuration metadata)
- Cell 18: Final validation (assert split contract is satisfied)
- Cell 19: Conclusions (explain importance of group-based evaluation for UAV video frames)
- Cell 20: Artifact generation (save manifests, reports, and visualizations)

### Missing / Incomplete
- **Cell 2**: Input contract may not fully document expected formats (the project uses crop arrays via `CropArrayDataset`)
- **Cell 5**: Input validation may not verify that image-annotation correspondence is correct (every crop has a valid label)
- **Cell 6**: Image normalization may not properly explain the model input contract (float32 NCHW in [0,1], mean/std inside model)
- **Cell 7**: Bounding-box transformation may not validate geometry preservation after normalization/resizing
- **Cell 9**: Dataset grouping may not correctly identify video/sequence identifiers from the annotation filenames
- **Cell 10**: Group-aware partitioning may not properly prevent frames from same video/sequence crossing partitions
- **Cell 11**: Split distribution may not display class distributions per split
- **Cell 12**: Leakage verification may not implement explicit assertions for all three partition pairwise intersections
- **Cell 13**: Duplicate leakage analysis may not check image hashes across splits
- **Cell 14**: Class coverage may not identify classes absent from individual partitions
- **Cell 15**: Split reproducibility may not properly repeat with seed and compare
- **Cell 16**: Split visualization may lack proper labeling and execution mode marking
- **Cell 17**: Persist split manifests may not save with complete metadata (source identifiers, split assignments, config)

### Technical Impact
- Leaky splits (same video in train and test) would give optimistically biased evaluation results
- Improper normalization could cause model input mismatch between training and serving
- Without group-aware partitioning, evaluation does not reflect real UAV deployment performance

### Scientific Impact
- Without class coverage analysis, some classes may be missing from evaluation partitions leading to incomplete performance assessment
- Without reproducibility mechanism, results cannot be independently verified
- Without persistence of split manifests, downstream notebooks cannot reliably reference the same splits

### Technical Impact
- Leaky splits (same video in train and test) would give optimistically biased evaluation results
- Improper normalization could cause model input mismatch between training and serving
- Without group-aware partitioning, evaluation does not reflect real UAV deployment performance

### Scientific Impact
- Without class coverage analysis, some classes may be missing from evaluation partitions leading to incomplete performance assessment
- Without reproducibility mechanism, results cannot be independently verified
- Without persistence of split manifests, downstream notebooks cannot reliably reference the same splits

### Relevant Source Modules
- `src/uav_mlops/data/preprocess.py` - crop geometry and model input contract
- `src/uav_mlops/data/dataset.py` - `CropArrayDataset` and split arrays
- `src/uav_mlops/data/processed.py` - `SplitArrays`, `load_split`, `verify_processed`
- `src/uav_mlops/pipeline.py` - `stage_train`, split loading, `write_json`
- `src/uav_mlops/utils/reproducibility.py` - `seed_everything`, `seed_worker`
- `notebooks/_common.py` - workspace, mode detection

### Validation Strategy
1. Verify that input validation checks image-annotation correspondence
2. Confirm normalization demonstrates the model input contract correctly
3. Validate that group-aware splits produce empty pairwise intersections
4. Check that duplicate detection finds (or reports) duplicate references
5. Verify split manifests are saved with complete metadata

### Acceptance Criteria
- [ ] Notebook executes without errors in both REAL and SYNTHETIC modes
- [ ] Input contract is fully documented and validated
- [ ] Image normalization demonstrates the model input contract (float32 NCHW in [0,1])
- [ ] Bounding-box transformation validates geometry preservation
- [ ] Group-aware splits prevent same-video frames from crossing partitions
- [ ] Leakage verification asserts all three pairwise partition intersections are empty
- [ ] Duplicate leakage analysis checks image hashes across splits
- [ ] Class coverage identifies classes absent from partitions
- [ ] Split reproducibility confirmed with seed comparison
- [ ] Split visualizations have proper metadata (title, labels, units, legend, mode label)
- [ ] Split manifests persisted with source identifiers, split assignments, config metadata
- [ ] Final validation asserts split contract is satisfied

---
## Notebook 04 — Image Augmentation and Simulation

### Overview
Demonstrate realistic and deterministic image transformations relevant to UAV perception.

### Existing Implementation
- Notebook generated by `build_notebooks.py` with 27 cells
- Cell 1: Introduction (augmentation vs simulation)
- Cell 2: Experimental questions (how transformations affect visual quality and downstream inputs)
- Cell 3: Configuration and seeds (deterministic random generators)
- Cell 4: Original image selection (actual images when available)
- Cell 5: Baseline visualization (original RGB images)
- Cell 6: Geometric transformations (horizontal flip, rotation, cropping, resizing, translation; annotations transformed consistently)
- Cell 7: Photometric transformations (brightness, contrast, saturation, gamma adjustments)
- Cell 8: Noise simulation (deterministic Gaussian or other justified noise models)
- Cell 9: Blur simulation (motion blur and Gaussian blur)
- Cell 10: Atmospheric simulation (fog, reduced contrast, visibility degradation - identified as approximations)
- Cell 11: Transformation visualization (side-by-side comparisons)
- Cell 12: Parameter sensitivity (different transformation strengths affect on image appearance)
- Cell 13: Annotation preservation (bounding boxes remain geometrically correct after transformations)
- Cell 14: Determinism test (identical transformations using identical seeds; assert reproducibility)
- Cell 15: Image quality statistics (relevant statistics before and after perturbation)
- Cell 16: Augmentation policy (which transformations appropriate for training vs robustness evaluation)
- Cell 17: Invalid transformation detection (test invalid parameters and boundary cases)
- Cell 18: Findings (discuss limitations and expected benefits)
- Cell 19: Artifact generation (save transformation examples and experiment configurations)
- Cell 20: Conclusions (how this notebook supports subsequent model robustness evaluation)

### Technical Impact
- Non-deterministic transformations would make robustness results unreproducible
- Inconsistent annotation transformation would produce mismatched image-label pairs
- Unjustified or unrealistic perturbations would not represent real UAV conditions

### Relevant Source Modules
- `src/uav_mlops/data/preprocess.py` - resize, crop, geometry operations
- `src/uav_mlops/pipeline.py` - stage orchestration
- `notebooks/_common.py` - workspace, mode detection, seeding
- `src/uav_mlops/testing/sim_conditions.py` - perturbation conditions (if available)

### Validation Strategy
1. Verify all random generators are seeded deterministically
2. Confirm annotations are transformed consistently with geometric operations
3. Verify blur/atmospheric simulations are properly labeled as approximations
4. Check that determinism test asserts reproducibility
5. Validate that augmentation policy clearly separates training vs evaluation transformations

### Acceptance Criteria
- [ ] Notebook executes without errors in both REAL and SYNTHETIC modes
- [ ] All random generators are seeded deterministically (seed=42)
- [ ] Actual images from dataset used when available
- [ ] Geometric transformations consistently transform annotations
- [ ] Photometric transformations use justified ranges
- [ ] Blur and atmospheric simulations documented as approximations
- [ ] Transformation visualizations have proper metadata (title, labels, units, legend, mode label)
- [ ] Parameter sensitivity systematically explores strength values
- [ ] Annotation preservation verifies geometric correctness after transformations
- [ ] Determinism test asserts reproducibility
- [ ] Image quality statistics calculated before/after perturbation
- [ ] Augmentation policy clearly separates training vs evaluation transformations
- [ ] Invalid transformation detection tests boundary cases

---
## Notebook 05 — Model Architecture and Training

### Overview
Demonstrate the actual model architecture, its input/output contract, and a complete reproducible training workflow.


### Missing / Incomplete
- **Cell 2**: Task definition may not resolve the mismatch between dataset annotations (bounding boxes) and model architecture
- **Cell 3**: Model design rationale may not evaluate the existing MobileNetV3 against the task
- **Cell 5**: Device selection may not have proper CPU/MPS fallback logic for Apple Silicon
- **Cell 6**: Dataset loading may not load the correct partitions (train/val/test)
- **Cell 7**: DataLoader configuration may not properly handle memory constraints and deterministic behavior
- **Cell 8**: Model initialization may not properly verify num_classes matches dataset
- **Cell 9**: Architecture inspection may not display all required metadata (parameter counts, input/output dims)
- **Cell 10**: Forward-pass validation may not properly validate tensor shapes
- **Cell 11**: Loss function may not explain why it matches the task
- **Cell 12**: Optimizer may not properly explain learning rate, weight decay, and scheduler
- **Cell 13**: Training loop may not display proper progress
- **Cell 15**: Learning curves may lack proper labeling and mode identification
- **Cell 16**: Overfitting analysis may not compare training vs validation properly
- **Cell 17**: Checkpointing may not save the best validated checkpoint with complete metadata
- **Cell 18**: Training reproducibility may not record all required information (config, seed, manifest, version, software versions)
- **Cell 19**: Training summary may not report actual duration, epochs, metrics, checkpoint location
- **Cell 20**: Final model validation may not verify checkpoint loads and produces valid predictions
- **Criterion**: Never fabricate performance metrics when REAL data or training is unavailable

### Technical Impact
- Mismatch between task definition and model architecture would cause runtime errors or meaningless results
- Improper device selection could crash on Apple Silicon or fall back to CPU unnecessarily
- Without proper checkpointing, trained model cannot be recovered for downstream tasks
- Without reproducibility record, training results cannot be independently verified

### Relevant Source Modules
- `src/uav_mlops/models/model_factory.py` - build_model, resolve_device
- `src/uav_mlops/models/backbone.py` - Classifier, build_backbone, SUPPORTED backbones
- `src/uav_mlops/training/train.py` - run_training, fit
- `src/uav_mlops/training/trainer.py` - evaluate, predict
- `src/uav_mlops/data/preprocess.py` - to_model_input, model input contract
- `src/uav_mlops/data/processed.py` - load_dataset_manifest, load_split, verify_processed
- `src/uav_mlops/utils/reproducibility.py` - seed_everything, environment_info, seed_worker
- `src/uav_mlops/utils/config.py` - load_named, config_hash

### Acceptance Criteria
- [ ] Notebook executes without errors in both REAL and SYNTHETIC modes
- [ ] Task definition is resolved and documented (input, target, prediction, loss, metrics)
- [ ] Model design rationale evaluates existing architecture against task
- [ ] Device selection has CPU/MPS fallback logic for Apple Silicon
- [ ] Correct training/validation/test partitions are loaded
- [ ] DataLoader configured with appropriate batch size, workers, deterministic behavior
- [ ] Model initialized through project module with num_classes verification
- [ ] Architecture inspection displays summary, layers, parameter counts, input/output dims
- [ ] Forward-pass validation validates tensor shapes and numerical outputs
- [ ] Loss function explained and matches the task
- [ ] Optimizer configured with lr, weight_decay, scheduler
- [ ] Training loop displays progress
- [ ] Learning curves visualized with proper metadata
- [ ] Overfitting analysis compares training vs validation performance
- [ ] Checkpoint saved with metadata
- [ ] Training reproducibility recorded (config, seed, manifest, version, software versions)
- [ ] Training summary reports duration, epochs, metrics, checkpoint location
- [ ] Final model validation verifies checkpoint loads and produces valid predictions
- [ ] No fabricated performance metrics

---
## Notebook 06 — Training Evaluation and Error Analysis

### Overview
Evaluate the trained model rigorously and understand its failure modes.

### Existing Implementation
- Notebook generated by `build_notebooks.py` with 23 cells
- Cell 1: Introduction (difference between training and independent evaluation)
- Cell 2: Evaluation protocol (held-out test partition)
- Cell 3: Model checkpoint loading (actual trained model)
- Cell 4: Test dataset loading (test partition without training augmentations)
- Cell 5: Prediction generation (inference mode)
- Cell 6: Evaluation metric implementation (appropriate metrics for the task)
- Cell 7: Overall performance (main evaluation results)
- Cell 8: Per-class evaluation (performance by class)
- Cell 9: Confusion matrix (clearly labelled where applicable)
- Cell 10: Precision-recall analysis (curves and trade-offs)
- Cell 11: Confidence analysis (prediction confidence and errors)
- Cell 12: False-positive analysis (representative false positives)
- Cell 13: False-negative analysis (representative false negatives)
- Cell 14: Difficult sample analysis (visualize difficult test examples)
- Cell 15: Class imbalance impact (relationship between class frequency and performance)
- Cell 16: Error categorization (categorize failures where evidence exists)
- Cell 17: Performance comparison (training, validation, and test performance)
- Cell 18: Statistical interpretation (uncertainty and limitations; confidence intervals/bootstrap where justified)
- Cell 19: Conclusions (strengths, weaknesses, improvement opportunities)
- Cell 20: Artifact generation (save metrics, plots, and error examples)

### Missing / Incomplete
- **Cell 2**: Evaluation protocol may not properly document the held-out test partition separation
- **Cell 3**: Checkpoint loading may not properly verify the checkpoint exists and is valid
- **Cell 4**: Test dataset loading may not remove training augmentations
- **Cell 5**: Prediction generation may not use inference mode (model.eval())
- **Cell 6**: Evaluation metric implementation may not handle the actual task type (classification vs detection)
- **Cell 7**: Overall performance may not display main evaluation results with proper mode labeling
- **Cell 8**: Per-class evaluation may not analyze performance across all classes
- **Cell 9**: Confusion matrix may not be clearly labelled with class names
- **Cell 10**: Precision-recall analysis may not generate proper curves with axis labels
- **Cell 11**: Confidence analysis may not properly analyze prediction confidence
- **Cell 12**: False-positive analysis may not identify representative false positives
- **Cell 13**: False-negative analysis may not identify representative false negatives
- **Cell 14**: Difficult sample analysis may not visualize difficult test examples
- **Cell 15**: Class imbalance impact may not investigate class frequency vs performance relationship
- **Cell 16**: Error categorization may not categorize failures properly
- **Cell 17**: Performance comparison may not compare training/validation/test properly
- **Cell 18**: Statistical interpretation may not use confidence intervals or bootstrap estimates
- **Cell 19**: Conclusions may not identify strengths, weaknesses, and improvement opportunities
- **Criterion**: Do not report classification metrics as a substitute for detection metrics

### Technical Impact
- Using wrong metrics for the task type would produce meaningless or misleading results
- Without proper checkpoint loading, evaluation cannot run
- Without inference mode, results may include training-time operations (dropout, etc.)

### Scientific Impact
- Without per-class evaluation, performance on minority classes would be unknown
- Without confusion matrix, error patterns are not visible
- Without statistical interpretation, uncertainty in measurements is not quantified

### Required Correction
1. Ensure Cell 2 properly documents the held-out test partition and its separation from training
2. Ensure Cell 3 loads the actual trained model checkpoint with verification
3. Ensure Cell 4 loads test partition without training augmentations
4. Ensure Cell 5 generates predictions using inference mode (model.eval())
5. Ensure Cell 6 uses classification metrics appropriate for the 8-class crop classifier task (not detection metrics)
6. Ensure Cell 7 displays overall performance with proper mode labeling (REAL/SYNTHETIC)
7. Ensure Cell 8 analyzes performance by class with per-class precision, recall, F1, support
8. Ensure Cell 9 generates a clearly labelled confusion matrix with class names
9. Ensure Cell 10 generates precision-recall curves with axis labels, units, mode label
10. Ensure Cell 11 analyzes prediction confidence and errors
11. Ensure Cell 12 identifies representative false positives
12. Ensure Cell 13 identifies representative false negatives
13. Ensure Cell 14 visualizes difficult test examples
14. Ensure Cell 15 investigates class frequency vs performance relationship
15. Ensure Cell 16 categorizes failures where evidence exists
16. Ensure Cell 17 compares training, validation, and test performance
17. Ensure Cell 18 uses confidence intervals or bootstrap estimates where justified
18. Criterion: Do not report classification metrics as a substitute for detection metrics

### Relevant Source Modules
- `src/uav_mlops/evaluation/evaluator.py` - evaluate_session, classification_metrics
- `src/uav_mlops/training/metrics.py` - confusion_matrix, classification_metrics
- `src/uav_mlops/training/trainer.py` - evaluate, predict
- `src/uav_mlops/data/processed.py` - load_split
- `notebooks/_common.py` - mode detection

### Validation Strategy
1. Verify the correct metrics are used for the classification task
2. Validate checkpoint loads properly
3. Confirm test partition is without training augmentations
4. Verify predictions use inference mode
5. Check that confusion matrix is properly labelled
6. Validate statistical interpretation uses appropriate methods

### Acceptance Criteria
- [ ] Notebook executes without errors in both REAL and SYNTHETIC modes
- [ ] Evaluation protocol documents held-out test partition
- [ ] Model checkpoint loaded with verification
- [ ] Test dataset loaded without training augmentations
- [ ] Predictions generated using inference mode
- [ ] Classification metrics implemented appropriately for 8-class task
- [ ] Overall performance displayed with mode labeling
- [ ] Per-class evaluation with precision, recall, F1, support per class
- [ ] Confusion matrix clearly labelled with class names
- [ ] Precision-recall curves with axis labels, units, mode label
- [ ] Confidence analysis of predictions
- [ ] Representative false positives identified
- [ ] Representative false negatives identified
- [ ] Difficult sample analysis visualized
- [ ] Class imbalance impact analyzed
- [ ] Error categorization performed
- [ ] Training/validation/test performance compared
- [ ] Statistical interpretation with confidence intervals/bootstraps where justified
- [ ] Conclusions identify strengths, weaknesses, improvement opportunities
- [ ] No classification metrics reported as substitute for detection metrics
- [ ] Artifacts saved (metrics, plots, error examples)

---
## Notebook 07 — MLflow Experiment Tracking

### Overview
Demonstrate reproducible experiment tracking and traceability using local MLflow and SQLite.


### Technical Impact
- Without proper tracking, experiment reproducibility and traceability is lost
- Missing data handling that crashes prevents pipeline from continuing
- Without artifact inspection, model provenance is unclear

### Relevant Source Modules
- `src/uav_mlops/tracking/mlflow_tracker.py` - MLflow tracking integration
- `src/uav_mlops/pipeline.py` - MLflow integration in pipeline
- `src/uav_mlops/utils/reproducibility.py` - environment info, seeding
- `notebooks/_common.py` - mode detection, provenance recording

### Validation Strategy
1. Verify MLflow connects to the local SQLite backend
2. Validate experiment listing and run inspection works
3. Test that missing database is handled gracefully
4. Verify metric extraction works from recorded runs
5. Check artifact inspection works for stored models/evaluations

---
## Notebook 08 — ONNX Export and Parity

### Overview
Export the trained model to ONNX and verify that the exported model produces sufficiently similar outputs.

### Existing Implementation
- Notebook generated by build_notebooks.py with 24 cells
- Cell 1: Introduction (ONNX and framework-independent inference)
- Cell 2: Source model loading (load actual trained checkpoint)
- Cell 3: Model input contract (document input dimensions, data type, layout, normalization, output dimensions)
- Cell 4: Export configuration (load export settings)
- Cell 5: ONNX export (use project ONNX exporter)
- Cell 6: Export artifact inspection (verify file existence and metadata)
- Cell 7: ONNX graph validation (use ONNX checker)
- Cell 8: Graph inspection (display relevant graph information)
- Cell 9: ONNX Runtime initialization (inference session; supported providers)
- Cell 10: Input parity preparation (identical inputs for PyTorch and ONNX Runtime)
- Cell 11: PyTorch inference (generate reference outputs)
- Cell 12: ONNX inference (generate ONNX outputs)
- Cell 13: Numerical parity analysis (max abs difference, mean abs difference, relative error, tolerance checks)
- Cell 14: Prediction consistency (compare predicted classes or task-specific outputs)
- Cell 15: Batch-size validation (test supported batch sizes)
- Cell 16: Edge-case validation (representative valid input boundaries)
- Cell 17: Performance comparison (compare execution times when methodology controlled)
- Cell 18: Export acceptance gate (define and assert numerical parity criteria)
- Cell 19: Conclusions (explain discrepancies and possible causes)
- Cell 20: Artifact generation (save ONNX model metadata and parity reports)

### Missing / Incomplete
- **Cell 2**: Export configuration may not load all required settings
- **Cell 5**: ONNX export may fail silently or have issues with the chosen exporter
- **Cell 6**: Export artifact inspection may not verify all required metadata
- **Cell 7**: ONNX graph validation may not properly run the checker
- **Cell 8**: Graph inspection may not display all relevant information
- **Cell 9**: ONNX Runtime initialization may not handle provider availability (MPS, CPU)
- **Cell 10**: Input parity preparation may not create truly identical inputs
- **Cell 11**: PyTorch inference may not be in eval mode
- **Cell 12**: ONNX inference may not produce valid outputs
- **Cell 13**: Numerical parity analysis may not calculate all required metrics
- **Cell 14**: Prediction consistency may not compare classes properly
- **Cell 15**: Batch-size validation may not test multiple batch sizes
- **Cell 16**: Edge-case validation may not test input boundaries
- **Cell 17**: Performance comparison may not be properly controlled
- **Cell 18**: Export acceptance gate may not define clear parity criteria

### Technical Impact
- Failed ONNX export would prevent framework-independent inference
- Poor parity between PyTorch and ONNX would make deployed models unreliable
- Without proper input contract documentation, downstream consumers may use wrong input format
### Required Correction
1. Ensure Cell 2 loads the actual trained checkpoint through the project's load_model_from_checkpoint
2. Ensure Cell 3 fully documents the model input contract (float32 NCHW in [0,1], mean/std from model, input_size)
3. Ensure Cell 4 loads export configuration from project configs
5. Ensure Cell 5 uses the project's export_to_onnx function with proper parameters
6. Ensure Cell 7 runs onnx.checker.check_model with full_check=True and reports results
7. Ensure Cell 9 creates ONNX Runtime session with available provider (CPUExecutionProvider on Apple Silicon; MPS if supported)
8. Ensure Cell 10 creates identical inputs for both PyTorch and ONNX (using parity_inputs or similar)
9. Ensure Cell 11 runs PyTorch inference in eval mode with no_grad
10. Ensure Cell 12 runs ONNX inference with the created session
10. Ensure Cell 13 calculates max_abs_error, mean_abs_error, max_rel_error, prediction_agreement
11. Ensure Cell 14 compares predicted classes between PyTorch and ONNX
12. Ensure Cell 15 tests multiple batch sizes if the exporter supports dynamic batch
13. Ensure Cell 16 tests edge cases (smallest/largest reasonable inputs)
14. Ensure Cell 17 defines and asserts numerical parity criteria (atol, rtol, min_agreement)
### Relevant Source Modules
- `src/uav_mlops/export/export_onnx.py` - export_to_onnx, load_model_from_checkpoint, validate_onnx
- `src/uav_mlops/export/parity.py` - check_parity, make_session, parity_inputs, compare_logits
- `src/uav_mlops/models/model_factory.py` - build_model, resolve_device
- `src/uav_mlops/pipeline.py` - stage export
### Validation Strategy
1. Verify ONNX export runs successfully with the project's exporter
2. Validate that the ONNX model passes the onnx.checker
3. Confirm ONNX Runtime session creates with available provider
4. Verify parity analysis calculates all required metrics
5. Check prediction consistency between PyTorch and ONNX
6. Validate acceptance gate criteria are properly defined and asserted

---
## Notebook 09 — INT8 Quantization

### Overview
Evaluate model quantization and compare quantized inference with the original model.


---
## Notebook 10 — Edge Inference Benchmarking

### Overview
Measure inference performance and resource consumption on the actual development host.


---
## Notebook 11 — Simulation Robustness Evaluation


---
## Notebook 12 — Model Promotion and Registry


---
## Notebook 13 — Inference Service and Deployment

