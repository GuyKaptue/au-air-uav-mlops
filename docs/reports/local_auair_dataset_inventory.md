# Local AU-AIR Dataset Inventory (Phase 2 — audited)

**Status:** every number in this report was computed from the files on disk by `scripts/audit_dataset.py`, not copied
from a previous document. Re-run it to reproduce:

```bash
python scripts/audit_dataset.py            # writes outputs/audit/dataset_audit.json
python scripts/audit_dataset.py --no-checksums   # skips the 2.2 GiB hash
```

**This report supersedes the earlier version of this file.** The earlier version described an 80-frame subset and
concluded that eight-class training was impossible. That conclusion was correct for `data/raw/images/` but is no
longer true for the dataset actually used for training, which is derived from the 32,823-frame archive.

`data/raw/` is treated as read-only throughout: the archives are opened, hashed and read, never written.

---

## 1. What is in `data/raw` (as found)

| File | Bytes | SHA-256 |
|---|---|---|
| `annotations.json` | 65,230 | `dadacf0c481f7e82721966d3ff4e469fe3d631258114908108c879f71becfb72` |
| `auair2019annotations.zip` | 4,039,375 | `5cef55c2717b5fca01d2423cead29ba00913c3c12aa4590d04108d71a12b2f46` |
| `auair_images.zip` | 2,318,071,652 (2,210.7 MiB) | `bd31f8de50fd54182b3569d5671ad70cc3fcfe7e562313319ef9810f6e91e72b` |
| `images/` | 80 files, 5,815,388 bytes (5.5 MiB) | — (80 × `.jpg`) |

`auair_images.zip` contains **32,823 image members** totalling 2.26 GiB uncompressed.

## 2. Schema

Both annotation sources are a single JSON object with the keys `info`, `licenses`, `categories`, `annotations`.

* `categories` — 8 entries: `Human, Car, Truck, Van, Motorbike, Bicycle, Bus, Trailer`. These map 1:1 onto the
  project's canonical lowercase class list; no aliasing was required (`category_mapping` in the audit JSON records the
  mapping actually applied).
* `annotations` — one record per **box**, carrying the frame name, frame width/height, the box, and the class.
* Per-frame **telemetry** fields present in the records, as found in the file:
  `altitude, angle_phi, angle_psi, angle_theta, latitude, linear_x, linear_y, linear_z, longtitude, platform, time`.
  Note `longtitude` is misspelled in the source data; it is reproduced here as found, not corrected.

**Canonical class IDs** (`class_to_id` in the processed manifest):

| ID | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| Class | human | car | truck | van | motorbike | bicycle | bus | trailer |

## 3. Annotation integrity and image/annotation agreement

**`data/raw/annotations.json` (the 80-frame COCO subset)**

| Check | Result |
|---|---|
| Frames | 80 |
| Valid boxes | 335 |
| Rejected boxes | 0 |
| Frames with no valid box | 0 |
| Annotated names with a matching image file | **80 / 80** |
| Annotated names missing an image | 0 |
| Images with no annotation | 0 |

**`data/raw/auair2019annotations.zip` (the full corpus)**

| Check | Result |
|---|---|
| Frames | 32,823 |
| Boxes in file | 132,031 |
| Valid boxes | 131,977 |
| Rejected boxes | 54 (`non_positive_size`) |
| Frames with no valid box | 3 |
| Frames missing width/height | 0 |
| Duplicate image names | 0 |
| Source videos (groups) | 8 |

**Agreement between the two sources:** all **80 / 80** names from `annotations.json` are present in the archive's
annotation file, 0 absent. The 80-frame file is therefore a strict subset of the same release, and the two are
consistent for those frames.

**Agreement with images:** the archive holds 32,823 image members and the annotation file describes 32,823 frames. Only
1,400 of those frames were extracted locally (§5); the other 123,390 boxes are counted as `image_missing` by the
prepare step because their JPEG is not present on this workstation. That is an expected consequence of extracting a
subset, not a data defect.

## 4. Class distribution — natural corpus (131,977 valid boxes)

| Class | Boxes | Share |
|---|---|---|
| car | 102,581 | 77.73% |
| van | 9,992 | 7.57% |
| truck | 9,540 | 7.23% |
| human | 5,152 | 3.90% |
| trailer | 2,537 | 1.92% |
| bicycle | 1,128 | 0.85% |
| bus | 729 | 0.55% |
| motorbike | 318 | 0.24% |
| **Total** | **131,977** | **100%** |

The corpus is ~78% car with a 324:1 imbalance between the largest and smallest class. A uniform sample of a few
thousand frames would leave motorbike and bicycle with too few instances for a stable per-class metric.

## 5. The interim subset — `data/interim/images` (1,400 frames)

**Selection is a documented engineering decision, not a property of AU-AIR.** Frames were chosen rare-class-first
(seeded, seed=42, budget 1,400) from the archive, so that every class keeps enough instances to be learnable and
measurable. `data/manifests/frame_subset.json` records every selected frame name, the per-class and per-group counts,
the archive checksum and the targets.

| Check | Result |
|---|---|
| Files on disk | 1,400 (101.6 MiB) |
| Selected frames missing on disk | 0 |
| Files on disk that were not selected | 0 |
| Selected frames absent from the corpus annotations | 0 |
| Extracted vs verified (image size vs annotation) | 1,400 / 1,400, 0 mismatches, 0 unreadable |

**Effect of the enrichment** (share of the corpus → share of the subset):

| Class | Natural | Subset | Enrichment |
|---|---|---|---|
| car | 102,581 (77.73%) | 5,581 (64.99%) | 0.84× |
| van | 9,992 (7.57%) | 582 (6.78%) | 0.90× |
| truck | 9,540 (7.23%) | 573 (6.67%) | 0.92× |
| human | 5,152 (3.90%) | 408 (4.75%) | 1.22× |
| trailer | 2,537 (1.92%) | 435 (5.07%) | 2.64× |
| bicycle | 1,128 (0.85%) | 421 (4.90%) | 5.76× |
| bus | 729 (0.55%) | 325 (3.78%) | 6.85× |
| motorbike | 318 (0.24%) | 262 (3.05%) | 12.65× |

The requested target was not met for one class: **truck 573 of 600**, because the frames containing trucks were
exhausted before the target was reached. This is recorded in `unmet_targets` rather than hidden.

Because the subset is deliberately enriched, its class shares are **not** the corpus shares. Any statement about
AU-AIR's real-world class prior must use the natural column, not the subset column.

## 6. The processed dataset — `data/processed` (8,543 crops)

Crop parameters (`dataset_manifest.json`): `size=96`, `context_margin=0.15`, `min_box_side_px=8.0`,
`min_visible_fraction=0.6`, `resample=bilinear`. Provenance is recorded as `data_provenance: real`; content
fingerprint `fa7decc173f035c0…`.

**From 8,587 selected boxes to 8,543 crops:** 44 boxes rejected as `box_too_small` (min side < 8 px). The other
rejection counters belong to the whole annotation file (`non_positive_size` 54, `image_missing` 123,390) and are not
subtracted from the subset.

| Split | Crops | Groups | Classes present | Duplicate sample IDs | Non-positive boxes |
|---|---|---|---|---|---|
| train | 4,827 | 4 | 8 / 8 | 0 | 0 |
| val | 1,344 | 2 | 8 / 8 | 0 | 0 |
| test | 2,372 | 2 | 8 / 8 | 0 | 0 |
| **Total** | **8,543** | **8** | **8 / 8** | **0** | **0** |

Achieved fractions train 0.565 / val 0.157 / test 0.278 against targets 0.6 / 0.1 / 0.3 — the deviation is forced by
group-level assignment (whole videos move together), not by a bug. The manifest counts match a fresh recount from the
`*_meta.jsonl` files exactly.

### Class support per split

| Class | train | val | test |
|---|---|---|---|
| human | 264 | 36 | 102 |
| car | 3,207 | 905 | 1,446 |
| truck | 282 | 81 | 206 |
| van | 276 | 82 | 220 |
| motorbike | 183 | 29 | 48 |
| bicycle | 262 | 36 | 123 |
| bus | 120 | **122** | 81 |
| trailer | 233 | 53 | 146 |
| **Total** | **4,827** | **1,344** | **2,372** |

**All eight classes have non-zero support in all three splits** — the defect that made the 80-frame subset unusable is
resolved. Note that `bus` has *more* support in val (122) than in train (120); this is a property of which videos
contain buses, not an error.

## 7. Split integrity — group-aware, no leakage

The grouping variable is the source video id (the 14-digit timestamp in the frame name). Assignment is exhaustive over
groups and recorded in the manifest.

| Video | Split | Frames in corpus | Crops in subset |
|---|---|---|---|
| 20190829091111 | train | 2,592 | 214 |
| 20190905091750 | train | 5,734 | 488 |
| 20190905111947 | train | 771 | 82 |
| 20190906150731 | train | 6,986 | 4,072 |
| 20190905112522 | val | 5,358 | 762 |
| 20190905143505 | val | 1,580 | 586 |
| 20190905103112 | test | 6,840 | 947 |
| 20190905142119 | test | 2,962 | 1,436 |

**Leakage check: 8 groups total, 0 groups appear in more than one split, `clean: true`.** No frame, and therefore no
near-duplicate consecutive frame, is shared between train, val and test.

## 8. Verified limitations that constrain every claim the project can make

These are measured properties of the data, and they bound what Phases 4–6 may report.

1. **The corpus contains only 8 source videos.** The effective independent sample size is **8**, not 8,543. Crops from
   one flight are not independent observations of the world.

2. **The training split is dominated by a single video.** `20190906150731` supplies 4,072 of 4,827 training crops
   (**83.9%**); the other three training videos contribute 16.1% between them. Val and test are entirely disjoint
   videos, so evaluation measures cross-flight generalisation — a genuinely harder and more honest test than a random
   crop split, but one where train and test conditions differ by construction.

3. **Per-class support is concentrated in single videos.** The share of each class's total instances contributed by its
   single largest video: motorbike 64.5%, bicycle 59.4%, car 49.7%, trailer 44.4%, human 41.7%, van 40.9%, truck 35.4%,
   bus 29.8% (and for bus that largest video is in *val*). A per-class metric on 29 val motorbikes or 36 val bicycles is
   an estimate from essentially one flight sequence.

4. **Consequence for confidence intervals:** because the unit of independence is the video, any bootstrap CI that
   resamples *crops* will be far too narrow and will overstate certainty. Intervals must be clustered by `group`.

5. **Consequence for macro-F1:** with car at 66.4% of training crops, macro-F1 is dominated by the five smallest
   classes, each backed by a small number of videos. Macro-F1 is still the right selection metric for this problem, but
   its variance is large and a single-number comparison between two experiments on this data is weak evidence.

6. **The 80-frame subset in `data/raw/images/` is not the training data.** It remains useful only as a real-format
   smoke test. Any limitation previously documented for an 80-frame split applies to that subset alone and must not be
   carried over to the 1,400-frame dataset audited here.

7. **Nothing here is a full-AU-AIR result.** 1,400 of 32,823 frames were used. Reported metrics describe this enriched
   subset, and must be labelled as such.

## 9. What this changes for the remaining phases

* Phase 3/5 evaluation must report **group-clustered** bootstrap CIs and must state the video count behind each
  per-class number.
* Phase 4 experiments must be compared with an awareness that val has 2 videos and test has 2 videos; a val–test gap
  of a few points is expected and is not by itself evidence of a broken pipeline.
* Any claim about minority-class quality must name the support (e.g. "motorbike, n=29 val crops from 2 videos").
* The BatchNorm fix from Phase 1 was measured on the synthetic fixture and must not be presented as a real-data
  accuracy improvement.

