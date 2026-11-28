# Phase 1 — BatchNorm Evaluation-Mode Diagnostic Report

**Status: superseded an earlier version of this report that concluded "BatchNorm is not the cause". That
conclusion was wrong, and this version documents why.** The earlier diagnostic compared eval mode against
train mode on a `copy.deepcopy(model)` and reported *bit-identical* macro-F1 at all 15 epochs. A genuine
train-mode evaluation cannot be bit-identical to an eval-mode one — it normalises with the current batch's
statistics instead of the stored ones — so the comparison was not measuring what it claimed. The
measurements below show the gap is large and reproducible.

## Objective

Determine why the seeded synthetic pipeline run produced `val_macro_f1 = 0.0278` (chance) for every epoch
while `train_macro_f1` climbed to 0.94, and whether that defect could also prevent a real training run from
selecting a usable checkpoint.

## Fixture (exactly the integration test's)

Reproduced via `uav_mlops.testing.synthetic_auair.make_synthetic_auair(..., seed=11)` and the real
`dataset prepare` / `pipeline run` CLI paths.

| Parameter | Value |
|---|---|
| `make_synthetic_auair(..., seed=11)` | seed 11 |
| `dataset.crop.size` | 32 px |
| `dataset.split.min_samples_per_class_per_split` | 1 |
| `train.augment` | false |
| `train.epochs` | 15 |
| `train.batch_size` | 16 |
| `train.device` | cpu |

Splits: train 120 (15/class), val 24 (3/class), test 48 (6/class) — i.e. **8 optimiser steps per epoch**.

Reproduction scripts (kept as the evidence for this report):

| Script | Question it answers |
|---|---|
| `outputs/diagnostics/bn_eval_mode_probe.py` | Per-epoch eval-mode vs current-batch-statistic macro-F1, plus the predicted-class histogram |
| `outputs/diagnostics/bn_recalibration_probe.py` | Same weights, evaluated after rebuilding the running statistics in one training pass |
| `outputs/diagnostics/bn_momentum_comparison.py` | Exponential (0.1) vs cumulative BN statistics, identical seed |
| `outputs/diagnostics/synthetic_pipeline_numbers.py` | The full CLI pipeline and its gate report |

## Results

### The two modes disagree by a wide margin

`bn_eval_mode_probe.py`, identical weights in every row:

| Epoch | Train macro-F1 | Val macro-F1 (eval mode) | Val macro-F1 (batch statistics) | Val predicted classes |
|---|---|---|---|---|
| 1 | 0.7769 | **0.0278** | 0.8589 | 1 |
| 2 | 0.9139 | **0.0278** | 0.7777 | 1 |
| 3 | 0.9421 | **0.0278** | 0.8310 | 1 |
| 4 | 0.9333 | 0.8759 | 1.0000 | 8 |
| 5 | 0.9406 | 0.8759 | 0.9155 | 8 |
| 9 | 0.9499 | 0.9187 | 0.9143 | 8 |
| 15 | 0.9917 | 0.9187 | 0.9571 | 8 |

Two things are visible: eval mode predicts a **single class for every validation sample** for the first
three epochs, and it recovers on its own around epoch 4–7. `0.0278 = 1/36` is exactly the macro-F1 of a
constant predictor on this split (one class at F1 = 2/9, the other seven at 0), not a partially-learned
model.

### The weights are fine; the stored statistics are not

`bn_recalibration_probe.py`, at the collapse point (epoch 3), same weights:

| Reading | Val macro-F1 | Distinct classes predicted |
|---|---|---|
| Eval mode, as trained | **0.0278** | 1 |
| Train mode, current-batch statistics | 0.7627 | 7 |
| Eval mode, after one recalibration pass over the train split | **0.7893** | 8 |

Recalibration (`reset_running_stats()`, one forward pass in train mode with cumulative averaging) restores
the metric. Mean stored `running_var` barely moves (0.5179 → 0.5145), so this is not a scale problem: the
per-channel estimates are simply not yet the data's statistics.

### Cumulative statistics converge in one epoch; the exponential average does not

`bn_momentum_comparison.py`, same seed, only the BN update rule differs:

| Epoch | Eval macro-F1, momentum=0.1 | Classes | Eval macro-F1, cumulative | Classes |
|---|---|---|---|---|
| 1 | 0.0278 | 1 | **0.7042** | 7 |
| 2 | 0.0278 | 1 | 0.6228 | 7 |
| 3 | 0.0278 | 1 | 0.8381 | 8 |
| 4 | 0.0278 | 1 | 0.7530 | 7 |
| 5 | 0.0278 | 1 | 0.7476 | 7 |
| 6 | 0.0278 | 1 | 0.7571 | 7 |
| 7 | 0.8280 | 8 | 0.8292 | 8 |
| 15 | 0.9155 | 8 | 0.9155 | 8 |

- Epochs spent at chance: **6** with momentum 0.1, **0** with cumulative averaging.
- Best eval macro-F1: **0.9571 for both.** The exponential average is not more accurate, only slower.

## Root cause

BatchNorm's running statistics are what `model.eval()`, ONNX export and serving use. With a numeric
momentum they are an exponential moving average with a memory of `1/momentum` steps, so a layer needs
roughly that many optimiser steps before the stored statistics resemble the data. `momentum=0.1` over 8
steps per epoch leaves them badly wrong for the first ~6 epochs, during which eval mode saturates to a
constant prediction while the model is in fact learning normally.

This is not merely cosmetic, because **checkpoint selection and early stopping read exactly that metric**:

- `train.early_stopping` is `{metric: val_macro_f1, patience: 5, min_delta: 0}`.
- The broken run selected `best_epoch = 1` at a metric of 0.0278 and stopped at epoch 6 — the run was
  terminated inside the window where the metric cannot be trusted.
- The resulting checkpoint then failed the `clear_macro_f1 >= 0.7` gate at 0.0278, which is how the
  integration tests surfaced the problem.

## Correction implemented

`configs/model.yaml` now sets `bn_momentum: null`, selecting PyTorch's **cumulative moving average**: after
N steps the stored statistic is the exact mean over the N batches seen, so it converges within a single
epoch however few batches that epoch contains.

- `models/backbone.py::set_bn_momentum` accepts `float | None`, documents the measurement above, and still
  rejects out-of-range numerics.
- `models/model_factory.py` passes `None` through instead of `float()`-coercing it (which would have turned
  the explicit "cumulative" setting into a crash).
- `build_backbone`'s default changed from `0.1` to `None` for the same reason.

Numeric momentum is still supported and tested for anyone who wants an adaptive statistic on a long run.

## Evidence the correction works

The full CLI pipeline on the same fixture, after the change:

| Gate | Before | After | Threshold |
|---|---|---|---|
| `min_clear_macro_f1` | 0.0278 ✗ | **0.8775 ✓** | ≥ 0.70 |
| `min_worst_condition_macro_f1` | 0.0278 ✓ (relaxed) | 0.0167 ✓ (relaxed) | ≥ 0.00 |
| `max_degradation_drop` | 0.0 ✓ (relaxed) | 0.8609 ✓ (relaxed) | ≤ 1.0 |

- `best_epoch`: 1 → **10**; `val_macro_f1`: 0.0278 → **0.957**.
- Per-epoch eval-mode val macro-F1: `[0.704, 0.623, 0.838, 0.753, 0.748, 0.757, 0.829, 0.919, 0.914, 0.957, …]`
  — usable from epoch 1 instead of epoch 7.
- `tests/integration/test_cli_pipeline_synthetic.py`: 2 failed → **4 passed**.

## Regression tests

- `tests/unit/models/test_backbone_and_factory.py::test_default_bn_momentum_overrides_torchvision_mobilenet_value`
  — the shipped config must never let torchvision's 0.01 (or any EMA) back in by default.
- `tests/unit/models/test_backbone_and_factory.py::test_cumulative_bn_statistics_converge_within_one_epoch`
  — cumulative averaging is actually selected and tracks batches.
- `tests/unit/models/test_backbone_and_factory.py::test_numeric_bn_momentum_is_honoured_when_configured`
  — the configurable path still works.
- `tests/unit/training/test_trainer.py::test_eval_mode_is_usable_from_the_first_epoch` — the defect itself:
  after **one** epoch, eval mode must not be a constant predictor.

The pre-existing `test_eval_mode_matches_batch_statistics_regression` only asserted the *final* epoch
(> 0.5), which the buggy run satisfied once the EMA recovered at epoch 7. That is why it never caught this.

One further pre-existing test needed its premise corrected rather than its assertion weakened:
`test_early_stopping_triggers_when_nothing_improves` used `lr = 0.0` on the assumption that the metric then
freezes. It does not — `lr=0` freezes the weights, but BatchNorm running statistics are buffers that the
forward pass keeps updating, so eval macro-F1 legitimately improves until they converge. The test now
asserts the stopping rule itself (`epochs_run == best_epoch + patience` and `epochs_run < epochs`).

## Limitations

- All numbers above are from the **synthetic** fixture (colour-separable, 8 steps/epoch). They say nothing
  about AU-AIR accuracy; they identify a mechanism.
- The mechanism's severity depends on steps per epoch. The real prepared dataset has 8,543 crops at batch
  64 ≈ 133 steps/epoch, where the EMA converges well inside the first epoch. The cumulative average removes
  the transient entirely, which matters most for short runs, small datasets and the test fixtures.
- Cumulative averaging has an infinitely long memory, so on a long run it is slightly less adaptive to the
  evolving weight distribution than an EMA. The measured best metric was identical (0.9571) on this
  fixture; a real-data comparison belongs to the Phase 4 experiment matrix, not to this diagnostic.
