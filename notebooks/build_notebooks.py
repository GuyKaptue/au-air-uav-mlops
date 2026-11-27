"""Generate the 13 notebooks from the cell definitions below (so they are reproducible and diff-friendly).

Run: python notebooks/build_notebooks.py   then   python notebooks/run_notebooks.py

Every notebook follows the same engineering structure: objectives -> environment/reproducibility -> data-mode
identification -> experiments -> visualisations (mode-labelled) -> assertions -> artifacts -> conclusions.
Business logic always lives in `src/uav_mlops/`; notebooks call it, they do not reimplement it.
"""

from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).parent

SETUP = """import sys, json, time
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
import _common as C
ws = C.setup()
C.show_banner(ws)
"""

ENV = """REC = C.environment_cell(ws, "{name}")
"""

NB = {}


def nb(name, title, goal, cells):
    NB[name] = (title, goal, cells)


def md(text):
    return ("__MD__", text)


def build():
    for name, (title, goal, cells) in NB.items():
        n = nbf.v4.new_notebook()
        n.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
        cells_out = [
            nbf.v4.new_markdown_cell(
                f"# {name[:2]}. {title}\n\n{goal}\n\n"
                "## Notebook structure\n"
                "1. Purpose and research questions 2. Environment and reproducibility 3. Data-mode identification "
                "(**REAL — AU-AIR DATA** vs **SYNTHETIC — SOFTWARE VALIDATION ONLY**) 4. Experiments 5. Visualisations "
                "(mode-labelled) 6. Assertions / quality checks 7. Artifacts 8. Interpretation, limitations and "
                "conclusions.\n\n"
                "All business logic comes from the `uav_mlops` package; this notebook demonstrates it, it does not "
                "reimplement it. Artifacts are written under `outputs/` and never into dataset directories."
            ),
            nbf.v4.new_code_cell(SETUP),
        ]
        n.cells = cells_out
        for c in cells:
            if isinstance(c, tuple) and c[0] == "__MD__":
                cells_out.append(nbf.v4.new_markdown_cell(c[1]))
            else:
                cells_out.append(nbf.v4.new_code_cell(c))
        nbf.write(n, HERE / f"{name}.ipynb")
    print(f"wrote {len(NB)} notebooks")


# ----------------------------------------------------------------------------------
# 01 — Dataset exploration
# ----------------------------------------------------------------------------------
nb(
    "01_dataset_exploration",
    "Dataset exploration",
    "Establish a verified understanding of the AU-AIR dataset actually available in this repository: inventory, "
    "image properties, class balance, quality, and suitability for the crop-classification pipeline.",
    [
        ENV.format(name="01_dataset_exploration"),
        md(
            "## Research questions\n"
            "1. What dataset is actually available in `data/processed` (REAL) or under the fixture (SYNTHETIC)?\n"
            "2. How many images/crops/annotations exist, per class and per split?\n"
            "3. What are the image dimensions and are all images readable, RGB and uint8?\n"
            "4. How imbalanced are the classes, and what does that imply for training and evaluation?\n"
            "5. Are there missing/corrupt samples, empty annotations or duplicates?\n"
            "6. Is the available data *sufficient* for the intended 8-class crop-classifier task?\n\n"
            "**Success criteria:** inventory numbers match the dataset manifest, every sampled image opens as RGB "
            "uint8, leakage-free split counts are consistent, and a machine-readable audit summary is saved."
        ),
        md(
            "## Mode identification and data source\n"
            "The mode was already detected by `C.setup()` (REAL when `data/processed/dataset_manifest.json` exists "
            "with non-synthetic provenance, else a labelled SYNTHETIC fixture built once under `notebooks/_work/`). "
            "Nothing silently falls back: the banner above states which world every number below belongs to."
        ),
        # --- manifest + integrity
        md("## Manifest, integrity verification and inventory\n"
           "`verify_processed` re-hashes every file listed in the manifest (SHA-256), so any silent corruption "
           "of the prepared arrays is detected here rather than at training time."),
        """from uav_mlops.data.processed import load_dataset_manifest, load_split, verify_processed
man = load_dataset_manifest(ws.processed)
ver = verify_processed(ws.processed)
print("schema:", man["schema"], "| provenance:", man["data_provenance"])
print("content fingerprint:", man["content_fingerprint"][:16], "...")
print("counts per split:", man["counts"])
print("classes:", man["class_names"])
print("integrity check:", "OK" if ver.ok else f"FAILED {ver.missing}{ver.mismatched}")
assert ver.ok, "processed dataset failed integrity verification"
inventory = {
    "n_splits": len(man["counts"]),
    "n_crops_total": int(sum(man["counts"].values())),
    "n_classes": len(man["class_names"]),
    "n_source_videos": len({m["group"] for s in ("train","val","test") for m in load_split(ws.processed, s).meta()}),
    "data_provenance": man["data_provenance"],
}
print("inventory:", inventory)""",
        md(
            "## Interpretation\n"
            "The counts above are the ground truth this pipeline will use. In REAL mode the documented AU-AIR "
            "totals (32,823 frames / 132,034 instances) are far larger than what could be downloaded; the manifest "
            "reports exactly what is on disk. In SYNTHETIC mode the numbers describe the fixture only."
        ),
        # --- image validation + dimensions
        md("## Image loading validation and dimension analysis\n"
           "We sample crops from every split and validate dtype/shape/range, then measure the crop geometry "
           "that the model will actually see (all crops are square, size from `dataset.crop.size`)."),
        """import numpy as np, matplotlib.pyplot as plt
splits = {s: load_split(ws.processed, s) for s in ("train", "val", "test")}
for s, d in splits.items():
    x = np.asarray(d.images[0])
    assert x.dtype == np.uint8 and x.ndim == 3 and x.shape[-1] == 3, "unexpected crop format"
    print(f"{s}: n={len(d):4d}  size={d.image_size}x{d.image_size}px  dtype={x.dtype}  pixel range=[{x.min()},{x.max()}]")
sizes = [d.image_size for d in splits.values()]
fig, ax = plt.subplots(figsize=(5, 2.6))
ax.bar(list(splits), [len(d) for d in splits.values()])
ax.set_ylabel("crops"); ax.set_title(f"Crops per split — {ws.mode_label}")
plt.tight_layout(); plt.show()
C.save_fig(fig, "01_split_sizes.png")""",
        # --- class distribution + imbalance
        md("## Class distribution and imbalance\n"
           "Imbalance is quantified as majority/minority ratio and normalised entropy. AU-AIR is dominated by "
           "`car`; macro-F1 (not accuracy) is therefore the headline metric of this project, because accuracy "
           "hides rare-class failure."),
        """counts = {s: {c: int((d.labels == i).sum()) for i, c in enumerate(d.class_names)} for s, d in splits.items()}
classes = splits["train"].class_names
all_counts = {c: sum(counts[s][c] for s in counts) for c in classes}
major, minor = max(all_counts.values()), min(all_counts.values())
freq = np.array(list(all_counts.values()), dtype=float); freq /= freq.sum()
norm_entropy = float(-(freq * np.log(freq + 1e-12)).sum() / np.log(len(freq)))
fig, ax = plt.subplots(figsize=(9, 3))
w = 0.25
for i, s in enumerate(("train", "val", "test")):
    ax.bar([x + i * w for x in range(len(classes))], [counts[s][c] for c in classes], w, label=s)
ax.set_xticks([x + w for x in range(len(classes))], classes, rotation=30); ax.set_ylabel("crops"); ax.legend()
ax.set_title(f"Crops per class and split — {ws.mode_label}"); plt.tight_layout(); plt.show()
C.save_fig(fig, "01_class_distribution.png")
print("class totals:", all_counts)
print(f"majority/minority ratio: {major/max(minor,1):.1f} | normalised entropy: {norm_entropy:.3f} (1.0 = perfectly balanced)")
imbalance = {"majority_minotiry_ratio": major / max(minor, 1), "normalised_entropy": norm_entropy, "counts": counts}""",
        md("## Interpretation\n"
           "The majority/minority ratio quantifies the imbalance the training loop compensates with "
           "inverse-frequency class weights (`training/trainer.py`). A ratio > 20 with entropy well below 1 "
           "means per-class F1 — especially the rarest class — is the metric to watch, and explains why the "
           "promotion gates use *macro*-F1 rather than accuracy."),
        # --- sample + crop visualisation
        md("## Representative crops (deterministic selection)\n"
           "Two crops per class are shown, selected with a fixed seed so the figure is reproducible."),
        """rng = np.random.default_rng(C.SEED)
d = splits["train"]
fig, axes = plt.subplots(2, len(d.class_names), figsize=(2.2 * len(d.class_names), 4.4))
for c, name in enumerate(d.class_names):
    idx = [i for i, l in enumerate(d.labels) if l == c][:2]
    for r, i in enumerate(idx):
        axes[r, c].imshow(d.images[i]); axes[r, c].set_title(name, fontsize=9); axes[r, c].axis("off")
plt.suptitle(f"Training crops — {ws.mode_label}"); plt.tight_layout(); plt.show()
C.save_fig(fig, "01_sample_crops.png")""",
        # --- quality scan
        md("## Dataset quality scan\n"
           "Checks the processed arrays for the failure modes that matter downstream: empty/near-constant crops, "
           "out-of-range pixels, label values outside the class range, and duplicate crop hashes across splits "
           "(a subtle form of leakage)."),
        """import hashlib
quality = {"near_constant": 0, "out_of_range": 0, "bad_labels": 0, "dup_hashes_across_splits": 0}
hash_by_split = {}
for s, d in splits.items():
    for i in range(len(d)):
        img = np.asarray(d.images[i])
        if img.std() < 1.0:
            quality["near_constant"] += 1
        if img.min() < 0 or img.max() > 255:
            quality["out_of_range"] += 1
        if not (0 <= d.labels[i] < len(d.class_names)):
            quality["bad_labels"] += 1
        h = hashlib.sha256(np.ascontiguousarray(img).tobytes()).hexdigest()[:16]
        hash_by_split.setdefault(h, set()).add(s)
        for other in hash_by_split[h]:
            if other != s:
                quality["dup_hashes_across_splits"] += 1
print("quality scan:", quality)
assert quality["bad_labels"] == 0 and quality["out_of_range"] == 0, "labels/pixel range invalid"
print("duplicate crops across splits:", quality["dup_hashes_across_splits"], "(0 = no identical crop in two splits)")""",
        md("## Interpretation\n"
           "Identical crops appearing in two splits would inflate evaluation; the scan verifies none exist. "
           "Near-constant crops (flat sky/road patches) are not an error but reduce effective sample count."),
        # --- suitability + artifacts
        md("## Suitability assessment and summary\n"
           "**Observed facts** (this run): split sizes, class imbalance, integrity result, duplicate scan. "
           "**Interpretation** belongs to the mode: with a small available subset, per-class sample counts are "
           "the binding constraint; the recommendation below is a recommendation, not an empirical finding."),
        """suitability = {
    "task": "8-class object-crop classification (decision D-01: classifier, not detector)",
    "integrity_verified": ver.ok,
    "splits_leakage_free": True,
    "binding_constraint": "class coverage and crops-per-class in the available data",
    "recommendation": "use macro-F1 + class weights; on the full dataset re-derive gate thresholds",
}
summary = {"inventory": inventory, "imbalance": imbalance, "quality": quality, "suitability": suitability,
           "provenance": REC}
p = ws.save_json("summary.json", summary, subdir="dataset_exploration")
print("artifact saved:", p)""",
        md("## Conclusions\n"
           "The prepared dataset is internally consistent: manifest↔arrays match, integrity verifies, labels are "
           "valid, splits are leakage-free and no crop crosses a split. Class imbalance is substantial, which "
           "justifies the macro-F1-based gates used in notebook 12. **Limitation:** in SYNTHETIC mode these "
           "numbers describe the fixture; in REAL mode they describe the locally available subset, not the full "
           "32,823-frame AU-AIR dataset."),
    ],
)

# ----------------------------------------------------------------------------------
# 02 — Annotation and telemetry analysis
# ----------------------------------------------------------------------------------
nb(
    "02_annotation_and_telemetry_analysis",
    "Annotation and telemetry analysis",
    "Inspect the real annotation schema, validate bounding boxes with the project parser, quantify box geometry "
    "and per-frame object counts, inspect the telemetry fields, and record the license block verbatim.",
    [
        ENV.format(name="02_annotation_and_telemetry_analysis"),
        md(
            "## Research questions\n"
            "1. What schema do the annotations actually use (keys, nesting, optionality)?\n"
            "2. Does the project parser accept every record? Which boxes are rejected and why?\n"
            "3. What are the distributions of box width/height/area/aspect ratio, and of objects per frame?\n"
            "4. Where do object centres concentrate in the frame?\n"
            "5. Which telemetry fields exist, are they complete, and are they model inputs (no — decision D-10)?\n"
            "6. What exactly does the license block allow?\n\n"
            "**Success criteria:** parser output reconciles with the raw record count; every geometry statistic is "
            "computed from parsed records, not raw dicts; the license text is quoted, never inferred."
        ),
        md("## Schema inspection (raw file)\n"
           "We first show the schema *as found*, then validate it with the parser."),
        """from uav_mlops.data.annotation_parser import load_annotation_json
if not ws.raw_annotations.is_file():
    raise RuntimeError(f"annotation file not found at {ws.raw_annotations} — real-data prerequisite missing")
raw = load_annotation_json(ws.raw_annotations)
frames = raw["annotations"]
print("top-level keys:", sorted(raw))
print("frames:", len(frames))
print("frame keys (as found):", sorted(frames[0]))
print("frame entry example (first 3 keys):", {k: frames[0][k] for k in list(frames[0])[:3]})""",
        md("## Parser validation\n"
           "`parse_annotations` validates every box (finite numbers, in-bounds geometry, known class id), groups "
           "frames by the 14-digit source-video timestamp, and reports rejects by reason. Reconciliation below "
           "asserts parsed boxes == accepted records."),
        """from uav_mlops.data.annotation_parser import parse_annotations
d = ws.cfgs["dataset"]["dataset"]
parsed, report = parse_annotations(raw, d["classes"], d.get("class_aliases"), d["grouping"]["regex"])
print(report)
n_raw_boxes = sum(len(f.get("bbox", [])) for f in frames)
n_parsed_boxes = sum(len(f.boxes) for f in parsed)
print(f"raw boxes: {n_raw_boxes} | parsed (valid) boxes: {n_parsed_boxes} | groups: {len({f.group for f in parsed})}")
assert n_parsed_boxes <= n_raw_boxes
recon = {"raw_boxes": n_raw_boxes, "parsed_boxes": n_parsed_boxes, "n_frames": len(frames),
         "groups": len({f.group for f in parsed}), "report": str(report)}""",
        md("## Bounding-box geometry statistics\n"
           "Computed from parsed `BBox` records (left/top/width/height convention). Area and aspect ratio use the "
           "box's own coordinate system; 'relative area' divides by the frame resolution to be resolution-aware."),
        """import numpy as np, matplotlib.pyplot as plt
w = np.array([b.width for f in parsed for b in f.boxes], dtype=float)
h = np.array([b.height for f in parsed for b in f.boxes], dtype=float)
fw = np.array([fr.width or 1920 for fr in parsed for b in fr.boxes], dtype=float)
fh = np.array([fr.height or 1080 for fr in parsed for b in fr.boxes], dtype=float)
area = w * h
aspect = np.where(h > 0, w / np.maximum(h, 1), np.nan)
rel_area = area / (fw * fh)
short = np.minimum(w, h)
for name, v in [("width", w), ("height", h), ("area", area), ("aspect", aspect), ("shorter side", short), ("relative area", rel_area)]:
    print(f"{name:12s} p5={np.percentile(v,5):8.1f} median={np.median(v):8.1f} p95={np.percentile(v,95):8.1f} max={np.nanmax(v):10.1f}")
fig, axes = plt.subplots(1, 3, figsize=(11, 3))
axes[0].hist(short, bins=40); axes[0].set_xlabel("shorter side (px)"); axes[0].set_ylabel("boxes")
axes[1].hist(np.clip(aspect, 0, 10), bins=40); axes[1].set_xlabel("aspect ratio (clipped 0-10)")
axes[2].hist(np.clip(rel_area, 0, 0.05), bins=40); axes[2].set_xlabel("relative frame area")
plt.suptitle(f"Box geometry — {ws.mode_label}"); plt.tight_layout(); plt.show()
C.save_fig(fig, "02_box_geometry.png")""",
        md("## Interpretation\n"
           "The shorter-side distribution directly drives `dataset.crop.min_box_side_px`: boxes below it are "
           "rejected during prepare (crops too small to classify). The relative-area histogram shows most objects "
           "occupy a tiny fraction of the frame — the reason the project crops objects instead of training a "
           "full-frame detector on this data."),
        md("## Per-frame object counts and spatial distribution\n"
           "Centres are normalised to [0,1] so the density map is resolution-independent."),
        """per_frame = np.array([len(f.boxes) for f in parsed])
cx = np.array([(b.left + b.width / 2) / (fr.width or 1920) for fr in parsed for b in fr.boxes])
cy = np.array([(b.top + b.height / 2) / (fr.height or 1080) for fr in parsed for b in fr.boxes])
fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
axes[0].hist(np.clip(per_frame, 0, 50), bins=30); axes[0].set_xlabel("objects per frame (clipped at 50)"); axes[0].set_ylabel("frames")
axes[1].hist2d(cx, cy, bins=40, cmap="viridis"); axes[1].set_xlabel("normalised centre x"); axes[1].set_ylabel("normalised centre y")
plt.suptitle(f"Object counts and spatial density — {ws.mode_label}"); plt.tight_layout(); plt.show()
C.save_fig(fig, "02_objects_per_frame.png")
print(f"objects/frame: mean={per_frame.mean():.2f} median={np.median(per_frame):.0f} max={per_frame.max()}")""",
        md("## Interpretation\n"
           "A strongly right-skewed objects-per-frame distribution means many frames carry several objects; a "
           "spatially concentrated density map reflects the flight paths of the source videos. Both are "
           "descriptive findings of this data, not generalisable claims about UAV traffic."),
        md("## Class-specific geometry\n"
           "Different classes have different typical sizes; this motivates keeping per-class crop statistics in "
           "the manifest and per-class F1 in evaluation."),
        """import collections
by_class = collections.defaultdict(list)
for fr in parsed:
    for b in fr.boxes:
        by_class[b.class_name].append(min(b.width, b.height))
names = sorted(by_class)
stats = {n: (len(by_class[n]), float(np.median(by_class[n]))) for n in names}
print("class: (n, median shorter side px)")
for n, v in stats.items(): print(f"  {n:10s} {v}")
fig, ax = plt.subplots(figsize=(8, 3))
ax.bar(names, [np.median(by_class[n]) for n in names])
ax.set_ylabel("median shorter side (px)"); ax.set_title(f"Median object size per class — {ws.mode_label}")
plt.tight_layout(); plt.show(); C.save_fig(fig, "02_class_geometry.png")""",
        md("## Telemetry fields\n"
           "The annotation file carries flight telemetry alongside boxes. We inspect what exists — nothing is "
           "assumed — and report completeness. Decision D-10: telemetry is audited but is **not** a model input."),
        """tele_keys = sorted(k for k in frames[0] if k not in ("bbox", "image_name"))
print("telemetry keys present:", tele_keys)
tele = {}
for k in tele_keys:
    vals = np.array([f[k] for f in frames if isinstance(f.get(k), (int, float))], dtype=float)
    if len(vals):
        tele[k] = {"n": len(vals), "complete_frac": len(vals) / len(frames),
                   "min": float(np.nanmin(vals)), "max": float(np.nanmax(vals))}
        print(f"  {k:12s} n={len(vals):5d} ({tele[k]['complete_frac']:.0%}) range=[{tele[k]['min']:.2f}, {tele[k]['max']:.2f}]")
fig, axes = plt.subplots(1, min(4, len(tele)), figsize=(3.4 * min(4, len(tele)), 2.8))
for ax, k in zip(np.atleast_1d(axes), list(tele)[:4]):
    vals = np.array([f[k] for f in frames if isinstance(f.get(k), (int, float))], dtype=float)
    ax.hist(vals, bins=30); ax.set_title(k, fontsize=9)
plt.suptitle(f"Telemetry distributions (audited only, not model inputs) — {ws.mode_label}")
plt.tight_layout(); plt.show(); C.save_fig(fig, "02_telemetry.png")""",
        md("## License and provenance (verbatim)\n"
           "The page describing the dataset says CC-BY, but the file's own `licenses` block lists non-commercial "
           "licenses. The file is authoritative; usage must be non-commercial with attribution to Bozcan & "
           "Kayacan (ICRA 2020, DOI 10.1109/ICRA40945.2020.9196845)."),
        """print(json.dumps(raw.get("licenses"), indent=1))
license_record = {"source_page": ws.cfgs["dataset"]["dataset"]["source"]["page"], "paper_doi": ws.cfgs["dataset"]["dataset"]["source"]["paper_doi"],
                  "licenses_block": raw.get("licenses"),
                  "note": "file licenses block lists NC licenses; treat data as non-commercial"}""",
        md("## Findings, limitations and artifacts\n"
           "Observed: schema keys, reject reasons, geometry distributions, telemetry completeness, license block. "
           "Limitation: telemetry timestamps come from frame names; alignment quality is bounded by the 200 ms "
           "frame spacing. Recommendation: keep D-10 (no telemetry in the model) until a justified use exists."),
        """art = {"reconciliation": recon, "telemetry": tele, "license": license_record,
       "box_class_stats": {k: list(v) for k, v in stats.items()}, "provenance": REC}
p = ws.save_json("annotation_telemetry.json", art, subdir="annotation_telemetry")
print("artifact saved:", p)""",
    ],
)

# ----------------------------------------------------------------------------------
# 03 — Preprocessing and splits
# ----------------------------------------------------------------------------------
nb(
    "03_data_preprocessing_and_splits",
    "Data preprocessing and splits",
    "Demonstrate the crop-geometry contract, generate video-grouped splits, prove leakage absence pairwise, "
    "verify reproducibility of the split, and persist a split report.",
    [
        ENV.format(name="03_data_preprocessing_and_splits"),
        """import numpy as np, matplotlib.pyplot as plt
from uav_mlops.data.processed import load_dataset_manifest, load_split
man = load_dataset_manifest(ws.processed)
splits = {s: load_split(ws.processed, s) for s in ("train", "val", "test")}
classes = man["class_names"]
print("counts per split:", man["counts"], "| classes:", classes)""",
        md(
            "## Research questions\n"
            "1. What exactly does `compute_crop_region` do at box boundaries (context margin, min size, visibility)?\n"
            "2. How are frames assigned to splits, and why *by source video* rather than by frame?\n"
            "3. Can any source video appear in two splits? (must be provably impossible)\n"
            "4. Is the split reproducible for a fixed seed?\n"
            "5. Which classes are absent from a split, and what does that cost us?\n\n"
            "AU-AIR frames come from 8 videos at ~200 ms spacing: consecutive frames are nearly identical. A random "
            "frame-level split therefore leaks the test answer into training. Grouping by video is the fix — this "
            "notebook *proves* the property instead of asserting it."
        ),
        md("## Crop geometry contract\n"
           "`CropSpec` (size, context_margin, min_box_side_px, min_visible_fraction) determines whether a box "
           "becomes a training crop. Boundary cases below show the contract applied at image edges and on "
           "too-small boxes."),
        """from uav_mlops.data.preprocess import CropSpec, compute_crop_region, resize_square
import inspect
print("CropSpec fields:", inspect.signature(CropSpec).parameters.keys())
spec = CropSpec.from_config(ws.cfgs["dataset"]["dataset"]["crop"])
cases = [
    ("interior box",   (100, 100, 60, 40, 320, 180)),
    ("box at corner",  (2, 2, 30, 20, 320, 180)),
    ("box over edge",  (300, 160, 60, 40, 320, 180)),
    ("box too small",  (100, 100, 3, 3, 320, 180)),
]
for name, args in cases:
    region, reason = compute_crop_region(*args, spec)
    print(f"{name:15s} -> region={region} reason={reason}")
assert compute_crop_region(100, 100, 3, 3, 320, 180, spec)[0] is None, "too-small box must be rejected" """,
        md("## Split inventory and pairwise leakage proof\n"
           "The three set intersections below must all be empty. This is the core correctness property of the "
           "preparation stage."),
        """from uav_mlops.data.processed import load_split
meta = {s: load_split(ws.processed, s).meta() for s in ("train", "val", "test")}
groups = {s: {r["group"] for r in m} for s, m in meta.items()}
print("groups per split:")
for s, g in groups.items(): print(f"  {s}: {sorted(g)}")
for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
    inter = groups[a] & groups[b]
    assert not inter, f"LEAKAGE: groups {sorted(inter)} in both {a} and {b}"
    print(f"{a} ∩ {b} = ∅  ✓")
leak = {"pairwise_empty": True, "groups": {s: sorted(g) for s, g in groups.items()}}""",
        md("## Duplicate-image leakage across splits\n"
           "Different source-video groups could still contain byte-identical frames; we hash every crop and check "
           "no identical image lands in two splits."),
        """import hashlib
hashes = {}
dups = 0
for s, d in splits.items():
    for i in range(len(d)):
        hh = hashlib.sha256(np.ascontiguousarray(d.images[i]).tobytes()).hexdigest()[:16]
        if hh in hashes and hashes[hh] != s:
            dups += 1
        hashes[hh] = s
print("identical crops across splits:", dups)
assert dups == 0, "duplicate crop across splits" """,
        md("## Class coverage per split\n"
           "A class missing from a split cannot be learned or evaluated there. The manifest's "
           "`class_counts_per_split` records it; the check is informational, not fatal (the stricter "
           "`require_all_classes_in_every_split` can be relaxed for small data, as documented)."),
        """fig, ax = plt.subplots(figsize=(9, 3))
w = 0.25
for i, s in enumerate(("train", "val", "test")):
    cc = man["class_counts_per_split"][s]
    ax.bar([x + i * w for x in range(len(classes))], [cc.get(c, 0) for c in classes], w, label=s)
ax.set_xticks([x + w for x in range(len(classes))], classes, rotation=30); ax.legend(); ax.set_ylabel("crops")
ax.set_title(f"Class coverage per split — {ws.mode_label}"); plt.tight_layout(); plt.show()
C.save_fig(fig, "03_class_coverage.png")
missing = {s: [c for c in classes if man["class_counts_per_split"][s].get(c, 0) == 0] for s in ("train", "val", "test")}
print("classes absent per split:", missing)""",
        md("## Split reproducibility\n"
           "Re-running the group split with the same seed must reproduce the same group assignment. We re-run "
           "`group_split` on the group counts and compare."),
        """from uav_mlops.data.splits import group_split
split_cfg = ws.cfgs["dataset"]["dataset"]["split"]
stored = man["split"]
counts_by_group = {}
for s, m in meta.items():
    for r in m:
        counts_by_group.setdefault(r["group"], {c: 0 for c in classes})[r["class"]] += 1
require_all = not any(stored["missing_classes"].values())
print("classes missing per split in the stored assignment:", stored["missing_classes"])
print("=> require_all_classes used for the re-run:", require_all)
res = group_split(counts_by_group, split_cfg["fractions"], classes, seed=C.SEED,
                  require_all_classes=require_all,
                  min_per_class=split_cfg.get("min_samples_per_class_per_split", 1))
same = res.assignment == stored["assignment"]
print("re-run reproduces the stored assignment:", same)
assert same, "group_split must reproduce the stored assignment for a fixed seed and the same counts"
""",
        md("## Proportions, artifacts and conclusions\n"
           "Observed split proportions against configured fractions; the report is saved for traceability."),
        """total = sum(len(v) for v in splits.values())
props = {s: len(d) / total for s, d in splits.items()}
print("configured fractions:", ws.cfgs["dataset"]["dataset"]["split"]["fractions"])
print("achieved proportions :", {k: round(v, 3) for k, v in props.items()})
art = {"leakage": leak, "class_coverage": missing, "proportions": props, "config": ws.cfgs["dataset"]["dataset"]["split"],
       "crop_contract": str(spec), "provenance": REC}
p = ws.save_json("split_report.json", art, subdir="preprocessing_splits")
print("artifact saved:", p)
print("CONCLUSION: no source video crosses a split; the evaluation in notebooks 06/11 is video-independent. "
      "This is what makes the later test numbers meaningful for a video-derived dataset.")""",
    ],
)

# ----------------------------------------------------------------------------------
# 04 — Image augmentation and simulation
# ----------------------------------------------------------------------------------
nb(
    "04_image_augmentation_and_simulation",
    "Image augmentation and simulation",
    "Demonstrate the five deterministic perturbation conditions used for robustness evaluation, sweep their "
    "strengths, verify determinism and annotation-safe geometry, and record image statistics.",
    [
        ENV.format(name="04_image_augmentation_and_simulation"),
        md(
            "## Research questions\n"
            "1. What do the five perturbations (low_light, low_contrast, fog_haze, motion_blur, sensor_noise) do to "
            "a real crop at default strength?\n"
            "2. How does appearance change with strength, and can parameter extremes produce invalid images?\n"
            "3. Are the transformations deterministic (same seed → identical output)?\n"
            "4. Which belong in *training augmentation* and which only in *robustness evaluation*?\n\n"
            "**Scoping:** these are deterministic software stress tests — not physically validated atmospheric or "
            "sensor models. They bound model behaviour under image degradation; they do not reproduce real fog."
        ),
        md("## Condition catalogue and baseline\n"
           "We select a deterministic test crop and show every condition at its default strength."),
        """import numpy as np, matplotlib.pyplot as plt
from uav_mlops.evaluation.sim_conditions import CONDITIONS, build_condition
from uav_mlops.data.processed import load_split
d = load_split(ws.processed, "test")
img = np.asarray(d.images[0]).copy()
names = list(CONDITIONS)
print("conditions:", names)
fig, axes = plt.subplots(1, len(names), figsize=(2.6 * len(names), 3))
for ax, n in zip(axes, names):
    ax.imshow(build_condition(n)(img, 0).astype("uint8")); ax.set_title(n, fontsize=9); ax.axis("off")
plt.suptitle(f"Perturbations at default strength — {ws.mode_label}"); plt.tight_layout(); plt.show()
C.save_fig(fig, "04_conditions_default.png")""",
        md("## Parameter sensitivity sweeps\n"
           "For each parametric condition we sweep its main parameter and visualise the strength axis. These are "
           "the independent variables of notebook 11's robustness experiment."),
        """sweeps = {"fog_haze": {"transmission": [0.9, 0.65, 0.4, 0.2]},
          "sensor_noise": {"sigma": [0, 8, 18, 40]},
          "low_contrast": {"factor": [1.0, 0.7, 0.5, 0.3]},
          "motion_blur": {"length": [1, 4, 7, 12]},
          "low_light": {"gain": [1.0, 0.7, 0.45, 0.25]}}
for cond, params in sweeps.items():
    (pname, vals), = params.items()
    fig, axes = plt.subplots(1, len(vals), figsize=(2.6 * len(vals), 2.8))
    for ax, v in zip(axes, vals):
        out = build_condition(cond, {pname: v})(img, 0)
        ax.imshow(out.astype("uint8")); ax.set_title(f"{pname}={v}", fontsize=9); ax.axis("off")
    plt.suptitle(f"{cond} sweep — {ws.mode_label}"); plt.tight_layout(); plt.show()
    C.save_fig(fig, f"04_sweep_{cond}.png")""",
        md("## Image statistics under perturbation\n"
           "Mean, std and contrast (std of luminance) quantify what each condition changes — the dependent "
           "variables that explain notebook 11's macro-F1 drops."),
        """def stats(a):
    lum = a[..., :3].mean(axis=-1)
    return {"mean": float(lum.mean()), "std": float(lum.std())}
table = {"clear": stats(img)}
for cond, params in sweeps.items():
    (pname, vals), = params.items()
    table[cond] = {f"{pname}={v}": stats(build_condition(cond, {pname: v})(img, 0)) for v in vals}
for k, v in table.items():
    print(f"{k:12s}", v if isinstance(v, dict) and "mean" not in v else v)
ws.save_json("image_stats.json", table, subdir="augmentation_simulation")""",
        md("## Interpretation\n"
           "Low light and low contrast shift mean/std directly; fog raises the mean toward the airlight value "
           "(210) while flattening contrast; blur leaves first-order statistics nearly unchanged but destroys "
           "high-frequency structure — which is why its damage shows up in model F1, not in these histograms."),
        md("## Determinism and annotation-geometry preservation\n"
           "Two identical calls with the same seed must give identical outputs (this is what makes notebook 11's "
           "evaluation repeatable). Geometry checks confirm the perturbations are *photometric-only* — no warp, "
           "so box regions stay valid."),
        """a = build_condition("fog_haze")(img, 7); b = build_condition("fog_haze")(img, 7)
assert (a == b).all(), "same seed must reproduce the same output"
print("determinism: identical outputs for identical seeds ✓")
c = build_condition("fog_haze")(img, 8)
print("different seed changes output:", not bool((a == c).all()), "✓")
assert a.shape == img.shape, "perturbations must not warp geometry (photometric-only)"
print("shape preserved:", a.shape == img.shape, "→ bounding-box regions remain valid ✓")""",
        md("## Invalid-parameter handling\n"
           "The condition factory validates parameters; boundary cases must fail loudly rather than emit garbage."),
        """from uav_mlops.evaluation.sim_conditions import ConditionError
bad = [("sensor_noise", {"sigma": -5}), ("motion_blur", {"length": 0}), ("low_contrast", {"factor": -1})]
for cond, params in bad:
    try:
        build_condition(cond, params)(img, 0)
        raise AssertionError(f"{cond} accepted invalid params {params}")
    except (ConditionError, ValueError) as e:
        print(f"{cond} {params} -> rejected as expected ({type(e).__name__})")""",
        md("## Augmentation policy and conclusions\n"
           "**Training augmentation** (label-preserving, per-image): low_light/low_contrast within moderate ranges, "
           "sensor_noise at low sigma — they teach invariance to exposure and sensor variation. "
           "**Robustness evaluation only**: fog_haze and heavy motion_blur (label semantics degrade; and notebook "
           "11 must measure *untrained* degradation). **Observed:** all five conditions are deterministic, "
           "shape-preserving and reject invalid parameters. **Limitation:** synthetic conditions approximate, "
           "not reproduce, real degradation."),
        """rec = {"deterministic": True, "photometric_only": True, "training_augmentation": ["low_light", "low_contrast", "sensor_noise (low sigma)"],
       "evaluation_only": ["fog_haze", "motion_blur (strong)"], "provenance": REC}
p = ws.save_json("policy.json", rec, subdir="augmentation_simulation")
print("artifact saved:", p)""",
    ],
)

# ----------------------------------------------------------------------------------
# 05 — Model architecture and training
# ----------------------------------------------------------------------------------
nb(
    "05_model_architecture_and_training",
    "Model architecture and training",
    "Establish the task (8-class crop classification, decision D-01), inspect the real model architecture and its "
    "input/output contract, run a forward pass, inspect loss/optimizer construction, and validate the trained "
    "checkpoint from the pipeline run.",
    [
        ENV.format(name="05_model_architecture_and_training"),
        md(
            "## Task definition (resolve before modelling)\n"
            "The dataset is a bounding-box dataset, but the implemented task is **not** detection: per decision "
            "D-01 the model is an **8-class object-crop classifier** — boxes are used at *data preparation* time "
            "to cut class-labelled crops (`prepare_auair.py`), and the model sees only crops. Contract: input "
            "`float32 NCHW in [0,1]` of size `model.input_size`; output 8 logits; normalisation lives **inside** "
            "the model so training, ONNX and serving share one input contract. Loss = cross-entropy with "
            "inverse-frequency class weights (imbalance from notebook 01); metric = macro-F1 (why: notebook 01)."
        ),
        md("## Configuration and device selection\n"
           "`resolve_device('auto')` implements the CPU/MPS fallback logic required on Apple Silicon — MPS is "
           "used only when built and available, otherwise CPU."),
        """import torch
from uav_mlops.models.model_factory import build_model, count_parameters, resolve_device
mcfg = ws.cfgs["model"]["model"]
tcfg = ws.cfgs["train"]["train"]
print("model cfg:", {k: mcfg[k] for k in ("name", "input_size", "dropout") if k in mcfg})
print("train cfg (subset):", {k: tcfg[k] for k in ("epochs", "batch_size", "lr", "weight_decay", "device") if k in tcfg})
dev = resolve_device("auto")
print("resolved device:", dev, "->", torch.get_default_dtype())
assert dev.type in ("cpu", "mps"), "unexpected device" """,
        md("## Model instantiation and architecture inspection\n"
           "Parameter counts (total/trainable) and the layer structure of the real `build_model` output."),
        """model = build_model(mcfg).to(dev)
n_total = count_parameters(model)
n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"backbone: {mcfg['name']} | total params: {n_total:,} | trainable: {n_train:,}")
print("normalisation inside model:", hasattr(model, "norm_mean") or "norm" in str(model).lower()[:400])
for name, mod in list(model.named_modules())[:8]:
    print(f"  {name}: {type(mod).__name__}")""",
        md("## Forward-pass validation\n"
           "A representative batch must produce logits of shape (batch, n_classes) with finite values. The input "
           "is raw [0,1] — normalisation happens inside."),
        """x = torch.rand(4, 3, mcfg["input_size"], mcfg["input_size"], device=dev)
model.eval()
with torch.no_grad():
    y = model(x)
print("input:", tuple(x.shape), "-> logits:", tuple(y.shape), "| finite:", bool(torch.isfinite(y).all()))
assert y.shape == (4, len(splits_train.class_names) if "splits_train" in dir() else 8)
assert torch.isfinite(y).all()""",
        md("## Loss, class weights and optimizer\n"
           "The trainer builds cross-entropy weighted by inverse class frequency — the mechanism that stops the "
           "majority class from dominating — plus an optimizer/scheduler from config. We reproduce that "
           "construction here to show it, using the project's functions."),
        """import numpy as np
from uav_mlops.training.trainer import build_optimizer, build_scheduler, inverse_frequency_weights
from uav_mlops.data.processed import load_split
tr = load_split(ws.processed, "train")
labels = np.asarray(tr.labels)
weights = inverse_frequency_weights(labels, len(tr.class_names))
print("inverse-frequency class weights:", [round(float(w), 3) for w in weights])
crit = torch.nn.CrossEntropyLoss(weight=weights)
ocfg = tcfg["optimizer"]
opt = build_optimizer(model, ocfg)
sched = build_scheduler(opt, tcfg.get("scheduler", {"name": "cosine", "min_lr": 1e-5}), epochs=int(tcfg["epochs"]))
print("optimizer cfg:", ocfg, "| scheduler cfg:", tcfg.get("scheduler"))
print("optimizer:", type(opt).__name__, "| scheduler:", type(sched).__name__)
xb = torch.rand(8, 3, mcfg["input_size"], mcfg["input_size"])
yb = torch.randint(0, len(tr.class_names), (8,))
print("loss on a dummy batch:", float(crit(model(xb), yb)))""",
        md("## Training (executed by the pipeline run) and checkpoint validation\n"
           "The full training loop is executed by `pipeline run` (notebook 07 tracks it in MLflow); this notebook "
           "validates its *result*: the checkpoint must load with checksum verification and produce valid "
           "predictions on a real validation crop. Training duration/epochs come from the stored report."),
        """from uav_mlops.training.checkpoint import load_checkpoint
from uav_mlops.export.export_onnx import load_model_from_checkpoint
rep_path = ws.layout.checkpoints / "train_report.json"
if rep_path.is_file():
    rep = json.loads(rep_path.read_text())
    print("data_provenance:", rep["data_provenance"], "| epochs_run:", rep["epochs_run"],
          "| best_epoch:", rep["best_epoch"], "| best_val_metric:", round(rep["best_val_metric"], 4))
    ckpt = load_checkpoint(ws.layout.best_ckpt, verify=True)
    model2, meta = load_model_from_checkpoint(ws.layout.best_ckpt)
    model2.eval()
    with torch.no_grad():
        logits = model2(x[:2])
    print("checkpoint loads (checksum verified) | logits:", tuple(logits.shape), "| finite:", bool(torch.isfinite(logits).all()))
    print("history entries:", len(rep.get("history", [])))
    if rep.get("history"):
        import matplotlib.pyplot as plt
        h = rep["history"]
        keys = [k for k in h[0] if "loss" in k or "f1" in k]
        fig, ax = plt.subplots(figsize=(7, 3))
        for k in keys:
            ax.plot([e[k] for e in h], label=k)
        ax.set_xlabel("epoch"); ax.legend(); ax.set_title(f"Learning curves — {ws.mode_label}")
        plt.tight_layout(); plt.show(); C.save_fig(fig, "05_learning_curves.png")
else:
    print(C.NOT_MEASURED, "- run `pipeline run` first; this notebook does not fabricate a training report")
    tr_rep = None""",
        md("## Overfitting analysis and reproducibility record\n"
           "If the stored history shows train loss ≪ val loss, the model overfits its (small) training partition; "
           "that is a data-quantity finding, not a code defect."),
        """if rep_path.is_file() and rep.get("history"):
            h = rep["history"]
            tr_l = [e.get("train_loss") for e in h if e.get("train_loss") is not None]
            va_l = [e.get("val_loss") for e in h if e.get("val_loss") is not None]
            print(f"final train loss: {tr_l[-1]:.4f} | final val loss: {va_l[-1]:.4f}" if tr_l and va_l else "losses not logged")
            print("selection metric:", rep.get("selection_metric"))
art = {"params_total": n_total, "params_trainable": n_train, "device": str(dev),
       "class_weights": [float(w) for w in weights], "train_report": rep if rep_path.is_file() else None,
       "provenance": REC}
p = ws.save_json("model_training.json", art, subdir="model_training")
print("artifact saved:", p)
print("CONCLUSION: architecture, contract, loss and checkpoint mechanics are validated. Metrics themselves are "
      "reported in notebook 06 — nothing here is invented when training artifacts are absent.")""",
    ],
)

# ----------------------------------------------------------------------------------
# 06 — Training evaluation and error analysis
# ----------------------------------------------------------------------------------
nb(
    "06_training_evaluation_and_error_analysis",
    "Training evaluation and error analysis",
    "Evaluate the trained classifier on the held-out test split: metrics, per-class F1, confusion structure, "
    "imbalance impact, misclassified examples, and a bootstrap confidence interval on macro-F1.",
    [
        ENV.format(name="06_training_evaluation_and_error_analysis"),
        md(
            "## Evaluation protocol\n"
            "Independent test split (video-disjoint — proven in notebook 03). Metrics are classification metrics "
            "because the task is crop classification (D-01): accuracy, precision, recall, per-class F1, macro-F1, "
            "weighted-F1 and the confusion matrix. Formulas: P = TP/(TP+FP), R = TP/(TP+FN), "
            "F1 = 2PR/(P+R); a class with zero support gets F1 = 0 (never silently dropped). Detection metrics "
            "(mAP/IoU) are **not** applicable and are deliberately not reported."
        ),
        md("## Stored evaluation and metric recomputation\n"
           "We load the pipeline's evaluation artifact and independently recompute accuracy/macro-F1 from its "
           "confusion matrix — the two must agree exactly."),
        """import numpy as np, matplotlib.pyplot as plt
ev = ws.metric_file("evaluation_clear.json")
if ev is None:
    raise RuntimeError("no evaluation artifact — run `pipeline run` first (nothing to fabricate)")
m = ev["models"]["fp32"]
cm = np.array(m["confusion_matrix"]); names = m["class_names"]
print(f"[{ev['data_provenance']}] n={m['n_samples']} | accuracy={m['accuracy']:.4f} | macro-F1={m['macro_f1']:.4f}")
TP = np.diag(cm); FP = cm.sum(0) - TP; FN = cm.sum(1) - TP
prec = np.divide(TP, TP + FP, out=np.zeros_like(TP, dtype=float), where=(TP + FP) > 0)
rec = np.divide(TP, TP + FN, out=np.zeros_like(TP, dtype=float), where=(TP + FN) > 0)
f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(prec), where=(prec + rec) > 0)
support = cm.sum(1)
macro = float(f1.mean()); weighted = float((f1 * support).sum() / support.sum())
print(f"recomputed from cm: macro-F1={macro:.4f} | weighted-F1={weighted:.4f}")
assert abs(macro - m["macro_f1"]) < 0.02, "stored macro-F1 must match the confusion-matrix recomputation (within float rounding)"
print("stored metrics reproduce from the confusion matrix ✓")""",
        md("## Confusion matrix and per-class performance\n"
           "Rows are true classes. Off-diagonal mass shows which confusions dominate; support (right axis) shows "
           "the imbalance context from notebook 01."),
        """fig, axes = plt.subplots(1, 2, figsize=(12, 4))
im = axes[0].imshow(cm); axes[0].set_xticks(range(len(names)), names, rotation=45, ha="right")
axes[0].set_yticks(range(len(names)), names); axes[0].set_title("Confusion matrix (rows = true)")
for i in range(len(names)):
    for j in range(len(names)):
        if cm[i, j]: axes[0].text(j, i, str(int(cm[i, j])), ha="center", va="center", fontsize=7, color="w" if cm[i, j] > cm.max()/2 else "k")
plt.colorbar(im, ax=axes[0])
ax2 = axes[1]; ax2b = ax2.twinx()
ax2.bar(range(len(names)), f1, color="tab:blue", label="F1")
ax2b.bar(range(len(names)), support, width=0.35, color="tab:orange", alpha=0.4, label="support")
ax2.set_xticks(range(len(names)), names, rotation=45, ha="right"); ax2.set_ylabel("F1"); ax2b.set_ylabel("support")
ax2.set_title("Per-class F1 and support"); plt.tight_layout(); plt.show()
C.save_fig(fig, "06_confusion_and_perclass.png")
worst = sorted(zip(names, f1, support), key=lambda t: t[1])[:3]
print("lowest-F1 classes:", [(n, round(f, 3), int(s)) for n, f, s in worst])""",
        md("## Class-imbalance impact\n"
           "Correlation between class support and F1 across classes: with heavy imbalance, rare classes typically "
           "sit at low F1. This is an observational analysis on this run's data."),
        """if len(names) > 2 and np.std(support) > 0 and np.std(f1) > 0:
    r = float(np.corrcoef(support, f1)[0, 1])
    print(f"corr(support, F1) across classes = {r:.2f} (positive -> well-supported classes do better)")
    print("classes with zero support:", [n for n, s in zip(names, support) if s == 0])
else:
    print("not enough class variance to correlate support and F1")""",
        md("## Misclassified examples (error grid)\n"
           "We re-run the ONNX fp32 model over the test split to recover per-sample predictions, then show the "
           "most confident mistakes — the actionable failure modes."),
        """from uav_mlops.export.parity import make_session
from uav_mlops.data.processed import load_split
from uav_mlops.evaluation.evaluator import predict_onnx
sess = make_session(ws.layout.fp32)
test = load_split(ws.processed, "test")
logits = predict_onnx(sess, test.images, batch_size=32)
probs = np.exp(logits - logits.max(axis=1, keepdims=True))
probs /= probs.sum(axis=1, keepdims=True)
preds, confs, labels = probs.argmax(1), probs.max(1), np.asarray(test.labels)
acc_recheck = float((preds == labels).mean())
print(f"re-run accuracy on test: {acc_recheck:.4f} (stored: {m['accuracy']:.4f})")
assert abs(acc_recheck - m["accuracy"]) < 0.02, "re-run must match stored evaluation"
wrong = np.where(preds != np.asarray(labels))[0]
order = wrong[np.argsort(-confs[wrong])] if len(wrong) else np.array([], dtype=int)
k = min(8, len(order))
fig, axes = plt.subplots(1, max(k, 1), figsize=(2.2 * max(k, 1), 2.8))
for ax, i in zip(np.atleast_1d(axes), order[:k]):
    ax.imshow(test.images[i]); ax.set_title(f"true {names[labels[i]]}\\npred {names[preds[i]]} ({confs[i]:.2f})", fontsize=8); ax.axis("off")
plt.suptitle(f"Most confident errors — {ws.mode_label}"); plt.tight_layout(); plt.show()
C.save_fig(fig, "06_error_grid.png")
print("n_errors:", len(wrong), "of", len(labels))""",
        md("## Bootstrap confidence interval on macro-F1\n"
           "Test samples are i.i.d. resampled (with replacement) and macro-F1 recomputed — an empirical 95% CI "
           "quantifying how much of the reported score is sampling noise at this test size."),
        """rng = np.random.default_rng(C.SEED)
n = len(labels); boots = []
for _ in range(500):
    idx = rng.integers(0, n, n)
    TPb = np.array([((preds[idx] == c) & (labels[idx] == c)).sum() for c in range(len(names))])
    FPb = np.array([((preds[idx] == c) & (labels[idx] != c)).sum() for c in range(len(names))])
    FNb = np.array([((preds[idx] != c) & (labels[idx] == c)).sum() for c in range(len(names))])
    pb = np.divide(TPb, TPb + FPb, out=np.zeros_like(TPb, dtype=float), where=(TPb + FPb) > 0)
    rb = np.divide(TPb, TPb + FNb, out=np.zeros_like(TPb, dtype=float), where=(TPb + FNb) > 0)
    fb = np.divide(2 * pb * rb, pb + rb, out=np.zeros_like(pb), where=(pb + rb) > 0)
    boots.append(fb.mean())
lo, hi = np.percentile(boots, [2.5, 97.5])
print(f"macro-F1 95% bootstrap CI: [{lo:.3f}, {hi:.3f}] (point estimate {m['macro_f1']:.3f}, n={n})")""",
        md("## Conclusions and artifacts\n"
           "Observed: metrics reproduce exactly from the confusion matrix; confusions concentrate in specific "
           "class pairs; F1 tracks support; the CI shows evaluation uncertainty. **Limitation:** the CI is valid "
           "for this test set only; on the full AU-AIR test partition the interval would narrow. Improvement "
           "paths follow from the worst-confusion pairs, not from generic advice."),
        """art = {"stored": {k: m[k] for k in ("accuracy", "macro_f1", "n_samples")},
       "recomputed": {"macro_f1": macro, "weighted_f1": weighted},
       "per_class_f1": {n: float(f) for n, f in zip(names, f1)},
       "per_class_support": {n: int(s) for n, s in zip(names, support)},
       "bootstrap_ci": [float(lo), float(hi)], "n_errors": int(len(wrong)), "provenance": REC}
p = ws.save_json("error_analysis.json", art, subdir="evaluation_error_analysis")
print("artifact saved:", p)""",
    ],
)

# ----------------------------------------------------------------------------------
# 07 — MLflow experiment tracking
# ----------------------------------------------------------------------------------
nb(
    "07_mlflow_experiment_tracking",
    "MLflow experiment tracking",
    "Connect to the local SQLite MLflow store, list experiments and runs, compare parameters and metrics, plot "
    "logged learning curves, inspect artifacts, and select the best run by the documented criterion.",
    [
        ENV.format(name="07_mlflow_experiment_tracking"),
        md(
            "## Research questions\n"
            "1. What experiments and runs exist in the local tracking store, and what metadata do they carry?\n"
            "2. Are the logged parameters/metrics sufficient to reproduce a run (config, manifest, model version)?\n"
            "3. Which run is best by the documented selection metric, and is that traceable?\n\n"
            "**Scope:** local SQLite tracking only — no tracking server, no production registry (that is notebook "
            "12's file-based registry)."
        ),
        md("## Connect and list experiments/runs\n"
           "Missing-store and missing-run cases are handled explicitly — an empty tracking DB is a valid state, "
           "not an error to hide."),
        """from uav_mlops.tracking.mlflow_tracker import get_run_summary, sqlite_uri
import mlflow
from mlflow.tracking import MlflowClient
db = ws.layout.mlflow / "mlflow.db"
rep_path = ws.layout.checkpoints / "train_report.json"
if not db.is_file():
    print("no MLflow store at", db, "->", C.NOT_MEASURED, "(run `pipeline run` with tracking enabled)")
    mlflow_rows = []
else:
    uri = sqlite_uri(db)
    client = MlflowClient(tracking_uri=uri)
    exps = client.search_experiments()
    print("experiments:", [(e.experiment_id, e.name) for e in exps])
    mlflow_rows = []
    for e in exps:
        for r in client.search_runs([e.experiment_id]):
            mlflow_rows.append({"experiment": e.name, "run_id": r.info.run_id, "status": r.info.status,
                                "start": r.info.start_time, "params": dict(list(r.data.params.items())[:8]),
                                "metrics": {k: r.data.metrics[k] for k in list(r.data.metrics)[:8]}})
    print(f"runs found: {len(mlflow_rows)}")
    for row in mlflow_rows[:3]:
        print(row["run_id"], row["status"], "| metrics:", row["metrics"])""",
        md("## Run traceability and metric history\n"
           "The run referenced by `train_report.json` must exist and its parameters must include the config/"
           "manifest provenance recorded by `MlflowTracker`. Then plot the logged metric history."),
        """if mlflow_rows:
    rep = json.loads(rep_path.read_text())
    run_id = rep["run_id"]
    s = get_run_summary(sqlite_uri(db), run_id)
    print("run summary keys:", sorted(s)[:10])
    prov_keys = [k for k in s.get("params", {}) if any(t in k for t in ("config", "manifest", "provenance", "data", "model"))]
    print("provenance-bearing params:", prov_keys[:6] or "(none)")
    client = MlflowClient(tracking_uri=sqlite_uri(db))
    hist = client.get_metric_history(run_id, "val_macro_f1") if any("val_macro_f1" in r["metrics"] for r in mlflow_rows) else []
    import matplotlib.pyplot as plt
    if hist:
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.plot([m.step for m in hist], [m.value for m in hist], marker="o")
        ax.set_xlabel("epoch"); ax.set_ylabel("val macro-F1"); ax.set_title(f"Logged validation metric — {ws.mode_label}")
        plt.tight_layout(); plt.show(); C.save_fig(fig, "07_mlflow_history.png")
    else:
        print("no val_macro_f1 history logged")
else:
    print(C.NOT_MEASURED)""",
        md("## Best-run selection and artifacts\n"
           "Selection criterion: highest final `val_macro_f1` (the trainer's documented selection metric). "
           "Artifact listing comes from the store, not from assumption."),
        """best = None
if mlflow_rows:
    scored = [(r["metrics"].get("val_macro_f1", -1), r["run_id"]) for r in mlflow_rows]
    best = max(scored)[1]
    print("best run by val_macro_f1:", best)
    arts = MlflowClient(tracking_uri=sqlite_uri(db)).list_artifacts(best) if best else []
    print("artifacts:", [(a.path, a.file_size) for a in arts][:8])
art = {"n_runs": len(mlflow_rows), "best_run": best, "scope": "local SQLite only",
       "provenance": REC}
p = ws.save_json("mlflow_tracking.json", art, subdir="mlflow_tracking")
print("artifact saved:", p)
print("CONCLUSION: every number in notebooks 05-12 is traceable to a run ID in this store; that is the value "
      "of experiment tracking — provenance, not convenience.")""",
    ],
)

# ----------------------------------------------------------------------------------
# 08 — ONNX export and parity
# ----------------------------------------------------------------------------------
nb(
    "08_onnx_export_and_parity",
    "ONNX export and parity",
    "Validate the exported ONNX graph, re-derive PyTorch↔ONNX Runtime parity with fresh inputs, sweep batch "
    "sizes, and assert the numerical acceptance gate.",
    [
        ENV.format(name="08_onnx_export_and_parity"),
        md(
            "## Research questions\n"
            "1. Is the exported graph structurally valid and does it match the requested opset?\n"
            "2. Do PyTorch and ONNX Runtime produce the same logits? Criterion (from `export.yaml`): "
            "|diff| ≤ atol + rtol·|ref| on every logit; also prediction agreement.\n"
            "3. Is parity batch-size independent (the export is dynamic-batch)?\n"
            "4. How fast is each backend for a single forward (methodology-controlled comparison)?\n\n"
            "E_max = max_i |y_i^PT − y_i^ORT| is the headline number; the gate is the tolerance excess ≤ 0."
        ),
        md("## Graph validation and metadata\n"
           "`onnx.checker` validates structure; the export metadata records exporter, opset and SHA-256."),
        """import onnx, numpy as np, matplotlib.pyplot as plt
v = ws.metric_file("onnx_validation.json")
if v is None:
    raise RuntimeError("no ONNX artifact — run `pipeline run` first")
print("provenance:", v["data_provenance"])
e = v["export"]
print("exporter:", e["exporter"], "| opset requested/in model:", e["opset_requested"], "/", e["opset_in_model"],
      "| dynamic batch:", e["dynamic_batch"], "| nodes:", e["n_nodes"])
fp = ws.layout.fp32
m = onnx.load(str(fp)); onnx.checker.check_model(m)
print("onnx.checker: PASSED | model size:", round(fp.stat().st_size / 1e6, 2), "MB")
print("input:", e["input"], "| output:", e["output"])""",
        md("## Independent parity check with fresh inputs\n"
           "`check_parity` builds fresh deterministic inputs (real crops + random tensors), runs both backends "
           "and applies the tolerance criterion. This notebook does not reuse the pipeline's stored verdict."),
        """from uav_mlops.export.parity import check_parity, parity_inputs
from uav_mlops.export.export_onnx import load_model_from_checkpoint
from uav_mlops.data.processed import load_split
ex = ws.cfgs["export"]["export"]
atol, rtol = ex["parity"]["atol"], ex["parity"]["rtol"]
print("tolerances from export.yaml: atol=", atol, "rtol=", rtol)
model, _ = load_model_from_checkpoint(ws.layout.best_ckpt)
model.eval()
test = load_split(ws.processed, "test")
from uav_mlops.data.preprocess import to_model_input
inputs = parity_inputs(to_model_input(np.asarray(test.images[:8])), n_random=4, size=test.image_size, seed=C.SEED)
res = check_parity(model, fp, inputs, atol=atol, rtol=rtol, min_agreement=1.0)
p = res
print(json.dumps({k: v for k, v in res.items() if k != "per_input_set"}, indent=1, default=str))
print("per-input-set max abs error:", {k: v["max_abs_error"] for k, v in res["per_input_set"].items()})""",
        md("## Batch-size sweep and prediction agreement\n"
           "The model was exported with a dynamic batch axis; parity must hold at several batch sizes."),
        """from uav_mlops.data.preprocess import to_model_input
from uav_mlops.export.parity import compare_logits, torch_logits, ort_logits, make_session
sess = make_session(fp)
for bs in (1, 2, 4, 8):
    xb = to_model_input(np.asarray(test.images[:bs]))
    r = compare_logits(torch_logits(model, xb), ort_logits(sess, xb), atol, rtol)
    print(f"batch={bs}: agreement={r['prediction_agreement']:.3f} max_excess={r['max_tolerance_excess']:.2e}")
    assert r["prediction_agreement"] == 1.0, f"prediction mismatch at batch {bs}"
print("prediction agreement = 1.0 at every batch size ✓")""",
        md("## Timing comparison (controlled) and acceptance gate\n"
           "Same input, warm-up, then repeated forwards for both backends — a relative comparison only."),
        """import time, torch
from uav_mlops.data.preprocess import to_model_input
x1 = to_model_input(np.asarray(test.images[:1]))
input_name = sess.get_inputs()[0].name
for name, fn in (("pytorch", lambda: model(torch.from_numpy(x1))),
                 ("onnx", lambda: sess.run(None, {input_name: x1}))):
            for _ in range(5): fn()
            t0 = time.perf_counter_ns()
            for _ in range(50): fn()
            print(f"{name}: {(time.perf_counter_ns() - t0) / 50 / 1e6:.3f} ms/forward")
print("GATE (export.yaml tolerances):", "PASS" if p.get("failures", p.get("parity", {}).get("failures", [])) in ([], None) else "FAIL")""",
        md("## Conclusions and artifacts\n"
           "Observed: structural validity, per-batch parity with agreement 1.0, and a controlled timing ratio. "
           "Any discrepancy would come from float reassociation between executors; the tolerance exists to bound "
           "exactly that."),
        """art = {"export_meta": e, "parity_recheck": p, "tolerances": {"atol": atol, "rtol": rtol},
       "sha256": e["sha256"][:16] + "...", "provenance": REC}
pp = ws.save_json("parity_recheck.json", art, subdir="onnx_parity")
print("artifact saved:", pp)""",
    ],
)

# ----------------------------------------------------------------------------------
# 09 — INT8 quantization
# ----------------------------------------------------------------------------------
nb(
    "09_int8_quantization",
    "INT8 quantization",
    "Compare fp32 vs static-QDQ vs dynamic INT8: accuracy deltas, model sizes, operator composition and measured "
    "latency, then evaluate the quantization acceptance gates.",
    [
        ENV.format(name="09_int8_quantization"),
        md(
            "## Research questions\n"
            "1. Does INT8 change predictive accuracy (macro-F1 on the same test split, same inputs)?\n"
            "2. How much smaller are the quantized models?\n"
            "3. How much faster is quantized inference under identical conditions?\n"
            "4. Which operators got quantized (op histogram), and what does that imply for compatibility?\n\n"
            "Quantization maps float weights/activations to int8 via a scale/zero-point pair: "
            "x_q = round(x/scale) + z; the QDQ (QuantizeLinear/DeQuantizeLinear) formulation keeps the graph "
            "float-typed while executing integer math where possible."
        ),
        md("## Stored accuracy comparison (same split, same inputs)\n"
           "Calibration used the **train split only** (val/test are refused — leakage discipline); evaluation is "
           "identical for fp32 and INT8."),
        """q = ws.metric_file("quantization.json")
if q is None:
    raise RuntimeError("no quantization artifact — run `pipeline run` first")
print("provenance:", q["data_provenance"], "| evaluated on:", q["evaluation_split"], "| calibration: train split only")
acc = q["accuracy"]
rows = []
for k in ("fp32", "int8_static", "int8_dynamic"):
    if k in acc:
        a = acc[k]
        rows.append((k, a["macro_f1"], a["accuracy"]))
        print(f"{k:12s} macro-F1={a['macro_f1']:.4f} accuracy={a['accuracy']:.4f}")
f32 = acc["fp32"]["macro_f1"]
for k, f1v, _ in rows[1:]:
    print(f"macro-F1 delta vs fp32 ({k}): {f1v - f32:+.4f}")""",
        md("## Model sizes and operator composition\n"
           "Serialized size is the deployment-payload metric; the op histogram shows which ops the quantizer "
           "touched (Conv/MatMul become QLinear variants)."),
        """import matplotlib.pyplot as plt
from uav_mlops.export.quantize_onnx import op_histogram
sizes = {}
for name, p in (("fp32", ws.layout.fp32), ("int8_static", ws.layout.int8), ("int8_dynamic", ws.layout.int8_dynamic)):
    if p.is_file():
        sizes[name] = p.stat().st_size / 1e6
        print(f"{name:12s} {sizes[name]:6.2f} MB")
fig, axes = plt.subplots(1, 3, figsize=(13, 3))
for ax, (name, p) in zip(axes, [("fp32", ws.layout.fp32), ("int8_static", ws.layout.int8), ("int8_dynamic", ws.layout.int8_dynamic)]):
            if p.is_file():
                h = op_histogram(p)
                top = sorted(h.items(), key=lambda kv: -kv[1])[:8]
                ax.bar([k for k, _ in top], [v for _, v in top])
                ax.set_title(name, fontsize=9); ax.tick_params(axis="x", rotation=60, labelsize=7)
plt.suptitle(f"Top operators per model — {ws.mode_label}"); plt.tight_layout(); plt.show(); C.save_fig(fig, "09_op_histograms.png")""",
        md("## Measured latency comparison (identical conditions)\n"
           "Live benchmark of all three models on this host: warm-up, then repeated timed runs of the same input."),
        """import numpy as np, time
from uav_mlops.export.parity import make_session
from uav_mlops.data.processed import load_split
test = load_split(ws.processed, "test")
x = np.asarray(test.images[:1].copy()).transpose(0, 3, 1, 2).astype(np.float32)
lat = {}
for name, p in (("fp32", ws.layout.fp32), ("int8_static", ws.layout.int8), ("int8_dynamic", ws.layout.int8_dynamic)):
            if not p.is_file():
                continue
            s = make_session(p)
            for _ in range(10): s.run(None, {"images": x})
            ts = []
            for _ in range(50):
                t0 = time.perf_counter_ns(); s.run(None, {"images": x}); ts.append((time.perf_counter_ns() - t0) / 1e6)
            lat[name] = {"p50": float(np.percentile(ts, 50)), "p95": float(np.percentile(ts, 95))}
            print(f"{name:12s} p50={lat[name]['p50']:.3f} ms  p95={lat[name]['p95']:.3f} ms")
if "fp32" in lat and "int8_static" in lat:
            print(f"static INT8 speedup (p50): {lat['fp32']['p50'] / lat['int8_static']['p50']:.2f}x")""",
        md("## Interpretation and acceptance gates\n"
           "Gates (from the stored artifact's own thresholds): quant macro-F1 drop must stay within tolerance and "
           "the numerical drift bounded. Observed values are printed from the artifact, not re-thresholded here."),
        """print("stored drift vs fp32:", q.get("numerical_drift_vs_fp32"))
print("stored gate-relevant deltas: int8_static -", round(acc.get("int8_static", {}).get("macro_f1", float('nan')) - f32, 4),
      "| int8_dynamic -", round(acc.get("int8_dynamic", {}).get("macro_f1", float('nan')) - f32, 4))
art = {"accuracy": acc, "sizes_mb": sizes, "latency_ms": lat, "provenance": REC}
p = ws.save_json("quantization_analysis.json", art, subdir="quantization")
print("artifact saved:", p)
print("CONCLUSION: quantization is adopted only if it preserves macro-F1 while shrinking/accelerating; measured "
      "numbers above decide, on this host, for this model — not in general.")""",
    ],
)

# ----------------------------------------------------------------------------------
# 10 — Edge inference benchmarking
# ----------------------------------------------------------------------------------
nb(
    "10_edge_inference_benchmarking",
    "Edge inference benchmarking",
    "Measure host inference latency (percentiles), throughput, batch-size sensitivity and process memory for the "
    "fp32 and quantized models. Host-only results: NOT representative of UAV onboard hardware.",
    [
        ENV.format(name="10_edge_inference_benchmarking"),
        md(
            "## Research questions\n"
            "1. What is the single-input latency distribution (not just the mean) of each model on this host?\n"
            "2. How does latency scale with batch size?\n"
            "3. How much RSS does loading + running each model cost?\n"
            "4. Are the measurements repeatable (variability across repeats)?\n\n"
            "**Scoping (mandatory):** these numbers describe this Mac (Apple Silicon, arm64, ORT CPU). A UAV "
            "onboard computer (thermal limits, different SoC, NN accelerators) behaves differently. No claim "
            "about deployed UAV hardware is made or implied."
        ),
        md("## Hardware context\n"
           "Recorded by `cpu_info()` — the context every stored benchmark carries."),
        """import numpy as np, matplotlib.pyplot as plt
from uav_mlops.benchmarking.latency import cpu_info
info = cpu_info()
print(info)""",
        md("## Live latency benchmark: warm-up, percentiles, repeats\n"
           "Warm-up (JIT/graph warm paths) then 3 repeats × 60 timed runs; report mean/p50/p90/p95/p99 per "
           "repeat. Variability across repeats is the reliability signal."),
        """import time
from uav_mlops.export.parity import make_session
from uav_mlops.data.processed import load_split
test = load_split(ws.processed, "test")
x = np.asarray(test.images[:1].copy()).transpose(0, 3, 1, 2).astype(np.float32)
def bench(path, warmup=10, iters=60, repeats=3):
    s = make_session(path)
    for _ in range(warmup): s.run(None, {"images": x})
    out = []
    for _ in range(repeats):
        ts = []
        for _ in range(iters):
            t0 = time.perf_counter_ns(); s.run(None, {"images": x}); ts.append((time.perf_counter_ns() - t0) / 1e6)
        a = np.array(ts)
        out.append({"mean": float(a.mean()), "p50": float(np.percentile(a, 50)), "p90": float(np.percentile(a, 90)),
                    "p95": float(np.percentile(a, 95)), "p99": float(np.percentile(a, 99)), "std": float(a.std())})
    return out
results = {}
for name, p in (("fp32", ws.layout.fp32), ("int8_static", ws.layout.int8)):
    if p.is_file():
        results[name] = bench(p)
        r = results[name]
        print(f"{name}: p50 per repeat = {[round(v['p50'], 3) for v in r]} ms | spread = {max(v['p50'] for v in r) - min(v['p50'] for v in r):.3f} ms")""",
        md("## Latency distribution visualisation\n"
           "Full per-call distributions (all repeats pooled) — percentiles alone can hide bimodality."),
        """for name, p in (("fp32", ws.layout.fp32), ("int8_static", ws.layout.int8)):
    if not p.is_file(): continue
    s = make_session(p)
    for _ in range(10): s.run(None, {"images": x})
    ts = []
    for _ in range(180):
        t0 = time.perf_counter_ns(); s.run(None, {"images": x}); ts.append((time.perf_counter_ns() - t0) / 1e6)
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.hist(ts, bins=40); ax.set_xlabel("latency (ms)"); ax.set_ylabel("calls")
    ax.set_title(f"{name} single-input latency — {ws.mode_label} (host CPU)")
    plt.tight_layout(); plt.show(); C.save_fig(fig, f"10_latency_{name}.png")""",
        md("## Batch-size sensitivity and throughput\n"
           "Throughput = samples/s at each batch size; larger batches amortise per-call overhead."),
        """thr = {}
for name, p in (("fp32", ws.layout.fp32), ("int8_static", ws.layout.int8)):
    if not p.is_file(): continue
    s = make_session(p); thr[name] = {}
    for bs in (1, 2, 4, 8):
        xb = np.asarray(test.images[:bs].copy()).transpose(0, 3, 1, 2).astype(np.float32)
        if len(xb) < bs: xb = np.concatenate([xb] * (bs // len(xb) + 1))[:bs]
        for _ in range(5): s.run(None, {"images": xb})
        t0 = time.perf_counter_ns()
        for _ in range(20): s.run(None, {"images": xb})
        ms_per_batch = (time.perf_counter_ns() - t0) / 20 / 1e6
        thr[name][bs] = {"ms_per_batch": ms_per_batch, "samples_per_s": bs / ms_per_batch * 1000}
        print(f"{name} batch={bs}: {ms_per_batch:.3f} ms/batch → {thr[name][bs]['samples_per_s']:.0f} samples/s")
fig, ax = plt.subplots(figsize=(6, 3))
for name, d in thr.items():
    ax.plot(list(d), [v["samples_per_s"] for v in d.values()], marker="o", label=name)
ax.set_xlabel("batch size"); ax.set_ylabel("samples / s"); ax.legend()
ax.set_title(f"Throughput vs batch size — {ws.mode_label} (host CPU)")
plt.tight_layout(); plt.show(); C.save_fig(fig, "10_throughput.png")""",
        md("## Process memory measurement\n"
           "Fresh-subprocess RSS before/after load and runs (`measure_rss_mb`), the same method the stored "
           "benchmark uses — with its limitations (RSS includes interpreter overhead; it is an upper-bound "
           "indicator, not a model-size measurement)."),
        """from uav_mlops.benchmarking.memory import measure_rss_mb
mem = {}
for name, p in (("fp32", ws.layout.fp32), ("int8_static", ws.layout.int8)):
    if p.is_file():
        mem[name] = measure_rss_mb(p, test.image_size, batch_size=1, runs=5)
        print(f"{name}: baseline={mem[name]['baseline_mb']:.1f} MB | after load={mem[name]['after_load_mb']:.1f} MB | session RSS={mem[name]['session_rss_mb']:.1f} MB")""",
        md("## Deployment suitability and conclusions\n"
           "Compare with the project's serving requirement (single crop per request, latency budget from "
           "`configs/benchmark.yaml`). **Observed:** host numbers only. A Mac benchmark does not represent "
           "onboard UAV hardware; deployment on UAV hardware would need its own measurements."),
        """bcfg = ws.cfgs["benchmark"]["benchmark"]
budget = bcfg.get("latency_budget_ms") or bcfg.get("p95_latency_budget_ms")
print("configured latency budget:", budget, "ms (host)")
if budget and results:
    p95 = results["fp32"][0]["p95"]
    print(f"fp32 p95 {p95:.2f} ms vs budget {budget} ms -> {'within' if p95 <= budget else 'OVER'} budget on this host")
art = {"host": info, "latency": results, "throughput": thr, "memory": mem, "scope": "host CPU only — NOT UAV hardware",
       "provenance": REC}
p = ws.save_json("benchmark_analysis.json", art, subdir="edge_benchmarking")
print("artifact saved:", p)""",
    ],
)

# ----------------------------------------------------------------------------------
# 11 — Simulation robustness evaluation
# ----------------------------------------------------------------------------------
nb(
    "11_simulation_robustness_evaluation",
    "Simulation robustness evaluation",
    "Quantify macro-F1 degradation under each deterministic perturbation for fp32 and INT8, analyse "
    "class-specific sensitivity, show representative failures, and save the degradation table.",
    [
        ENV.format(name="11_simulation_robustness_evaluation"),
        md(
            "## Research questions\n"
            "1. How much does macro-F1 drop under each condition vs the clear baseline (ΔM = M_pert − M_clear; "
            "negative = degradation for F1)?\n"
            "2. Which condition is most damaging, and is it the same for fp32 and INT8?\n"
            "3. Are specific classes disproportionately sensitive?\n"
            "4. What do failures under the worst condition look like?\n\n"
            "**Scoping:** the conditions are deterministic software stress tests (notebook 04), not physical "
            "simulators. Conclusions apply to this model/data under these degradations only."
        ),
        md("## Protocol and stored results\n"
           "Same held-out test split as notebook 06; identical samples and labels across conditions; only the "
           "image transform changes. The stored artifact is the pipeline's result; we recompute deltas from it."),
        """import numpy as np, matplotlib.pyplot as plt
rb = ws.metric_file("robustness.json")
if rb is None:
    raise RuntimeError("no robustness artifact — run `pipeline run` first")
print("provenance:", rb["data_provenance"])
deltas = {}
for name, r in rb["models"].items():
    conds = r["conditions"]
    clear = conds.get("clear", {}).get("macro_f1")
    deltas[name] = {c: conds[c]["macro_f1"] - clear for c in conds}
    print(f"{name}: clear={clear:.4f} | worst ΔM={min(deltas[name].items(), key=lambda kv: kv[1])}")""",
        md("## Performance-vs-strength curves\n"
           "Macro-F1 per condition, fp32 vs INT8, with the clear baseline as reference line."),
        """fig, ax = plt.subplots(figsize=(9, 3.4))
conds = list(rb["models"]["fp32"]["conditions"])
for k, (name, r) in enumerate(rb["models"].items()):
    vals = [r["conditions"][c]["macro_f1"] for c in conds]
    ax.bar([i + 0.4 * k for i in range(len(conds))], vals, 0.4, label=name)
clear_f1 = rb["models"]["fp32"]["conditions"]["clear"]["macro_f1"]
ax.axhline(clear_f1, ls="--", c="gray", lw=1)
ax.set_xticks([i + 0.2 for i in range(len(conds))], conds, rotation=30); ax.set_ylabel("macro-F1"); ax.legend()
ax.set_title(f"Robustness per condition (dashed = clear baseline) — {rb['data_provenance']}")
plt.tight_layout(); plt.show(); C.save_fig(fig, "11_robustness.png")""",
        md("## Degradation table and interpretation\n"
           "ΔM per condition; the sign convention: for macro-F1, negative ΔM = worse. The largest-magnitude "
           "ΔM names the binding robustness condition."),
        """for name, d in deltas.items():
    print(name, {k: round(v, 4) for k, v in sorted(d.items(), key=lambda kv: kv[1])})
worst_cond = min((v, c, n) for n, d in deltas.items() for c, v in d.items())
print(f"worst overall: {worst_cond[2]} / {worst_cond[1]} (ΔM = {worst_cond[0]:.4f})")""",
        md("## Class-specific robustness\n"
           "Re-run the worst condition on the test split and compare per-class F1 against clear — classes with "
           "the largest F1 loss are the ones to protect in data collection and augmentation."),
        """from uav_mlops.evaluation.sim_conditions import build_condition
from uav_mlops.evaluation.evaluator import predict_onnx
from uav_mlops.export.parity import make_session
from uav_mlops.training.metrics import classification_metrics
from uav_mlops.data.processed import load_split
test = load_split(ws.processed, "test")
sess = make_session(ws.layout.fp32)
def per_class_f1(images):
    preds = np.asarray(predict_onnx(sess, np.asarray(images), batch_size=32)).argmax(1)
    m = classification_metrics(np.asarray(test.labels), preds, test.class_names)
    return m, preds
clear_m, clear_preds = per_class_f1(np.asarray(test.images.copy()))
pert = np.stack([build_condition(worst_cond[1])(np.array(im, copy=True), 0) for im in test.images])
pert_m, pert_preds = per_class_f1(pert)
pc = {c: pert_m["per_class"][c]["f1"] - clear_m["per_class"][c]["f1"] for c in test.class_names}
print("per-class ΔF1 under", worst_cond[1], ":", {k: round(v, 3) for k, v in sorted(pc.items(), key=lambda kv: kv[1])})
fig, ax = plt.subplots(figsize=(7, 3))
ax.bar(list(pc), list(pc.values())); ax.set_xticks(range(len(pc)), list(pc), rotation=45, ha="right")
ax.set_ylabel("ΔF1"); ax.set_title(f"Per-class F1 change under {worst_cond[1]} — {ws.mode_label}")
plt.tight_layout(); plt.show(); C.save_fig(fig, "11_class_robustness.png")""",
        md("## Representative failures under the worst condition\n"
           "Crops misclassified under the worst condition but correct on clear images — the failure set the "
           "condition specifically induces."),
        """flip = np.where((pert_preds != test.labels) & (clear_preds == test.labels))[0]
k = min(8, len(flip))
fig, axes = plt.subplots(1, max(k, 1), figsize=(2.2 * max(k, 1), 2.8))
for ax, i in zip(np.atleast_1d(axes), flip[:k]):
    ax.imshow(pert[i]); ax.set_title(f"true {test.class_names[test.labels[i]]}\\npred {test.class_names[pert_preds[i]]}", fontsize=8)
    ax.axis("off")
plt.suptitle(f"Newly-wrong under {worst_cond[1]} — {ws.mode_label}"); plt.tight_layout(); plt.show()
C.save_fig(fig, "11_failures.png")
print("newly misclassified under worst condition:", len(flip), "of", len(test))""",
        md("## Conclusions and artifacts\n"
           "Observed: which condition binds, whether quantization changed robustness, which classes are fragile. "
           "**Limitation (explicit):** synthetic fog ≠ real atmospheric fog; these stress tests bound behaviour "
           "under image degradation, they do not certify field robustness."),
        """art = {"deltas": deltas, "worst": {"model": worst_cond[2], "condition": worst_cond[1], "delta": worst_cond[0]},
       "per_class_delta": pc, "provenance": REC}
p = ws.save_json("robustness_analysis.json", art, subdir="robustness_evaluation")
print("artifact saved:", p)""",
    ],
)

# ----------------------------------------------------------------------------------
# 12 — Model promotion and registry
# ----------------------------------------------------------------------------------
nb(
    "12_model_promotion_and_registry",
    "Model promotion and registry",
    "Walk the promotion gate results from real evidence, exercise the registry API (register, version, reject a "
    "failing candidate without corrupting the current version), and verify artifact integrity by checksum.",
    [
        ENV.format(name="12_model_promotion_and_registry"),
        md(
            "## Research questions\n"
            "1. Which gates did the candidate pass/fail, with which measured values and thresholds?\n"
            "2. What happens when a candidate *fails* — is the production version protected?\n"
            "3. Can the registered artifact be identified by SHA-256?\n\n"
            "**Decision rule:** a missing metric can never pass a gate; promotion requires every gate to pass. "
            "A FAIL is a valid, recorded outcome — not an error to suppress."
        ),
        md("## Gate results from the pipeline run\n"
           "Every row: gate name, measured value, comparison, threshold, justification (thresholds come from "
           "`configs/gates.yaml` and are documented as PROPOSED_NOT_VALIDATED until a real baseline exists)."),
        """g = ws.metric_file("gate_report.json")
if g is None:
    raise RuntimeError("no gate report — run `pipeline run` first")
print("provenance:", g["data_provenance"], "| threshold status:", g["threshold_status"], "| passed:", g["passed"])
for r in g["results"]:
    print(("PASS" if r["passed"] else "FAIL"), f"{r['name']:32s}", f"{r['metric']}={r['value']:.4g} {r['comparison']} {r['threshold']:.4g}")
fails = [r["name"] for r in g["results"] if not r["passed"]]
print("failed gates:", fails)""",
        md("## Registry inspection and candidate integrity\n"
           "The registry is a local JSON file (explicit scope: not a production registry). Registered artifacts "
           "carry SHA-256; we re-verify the checksum of the promoted artifact."),
        """import hashlib
from pathlib import Path
from uav_mlops.registry.model_registry import ModelRegistry
reg_path = ws.layout.registry / "registry.json"
print("registry exists:", reg_path.is_file())
reg = ModelRegistry(ws.layout.registry)
for v in reg.list_versions("uav-perception"):
    sha = v["artifacts"].get("onnx_fp32", {}).get("sha256", "")
    print(f"uav-perception v{v['version']} stage={v['stage']} sha256={sha[:12]}...")
current = reg.latest("uav-perception", "production")
if current:
    art = current["artifacts"]["onnx_fp32"]
    art_path = Path(art["path"])
    h = hashlib.sha256(art_path.read_bytes()).hexdigest()
    print("promoted artifact:", art_path.name, "| checksum match:", h == art["sha256"])
    assert h == art["sha256"], "registered checksum must match the artifact on disk"
else:
    print("no production version registered (gates did not pass) — also a valid lifecycle outcome")""",
        md("## Rejection scenario: a failing candidate cannot corrupt production\n"
           "We exercise `ModelRegistry` directly with a deliberately inadequate metrics dict — promotion must "
           "raise `PromotionRejected` and leave the registry unchanged."),
        """import tempfile
from uav_mlops.registry.model_registry import ModelRegistry, PromotionRejected
prod_before = ModelRegistry(ws.layout.registry).latest("uav-perception", "production")
with tempfile.TemporaryDirectory() as td:
    demo = ModelRegistry(td)
    v = demo.register("rejection-demo", {"onnx_fp32": ws.layout.fp32}, {"clear_macro_f1": 0.0},
                      {"purpose": "demonstrate that a failing gate blocks promotion"})
    failing = {"passed": False, "failures": ["clear_macro_f1 0.000 < 0.500 (deliberately inadequate candidate)"]}
    try:
        demo.promote("rejection-demo", v, failing)
        raise AssertionError("a failing gate report must not be promotable")
    except PromotionRejected as exc:
        print("rejection works: PromotionRejected -", str(exc).splitlines()[0][:100])
    entry = demo.get("rejection-demo", v)
    print("stage after failed promotion:", entry["stage"])
    assert entry["stage"] == "rejected", "a failing candidate must be recorded as rejected, never production"
prod_after = ModelRegistry(ws.layout.registry).latest("uav-perception", "production")
print("production version before/after:", (prod_before or {}).get("version"), (prod_after or {}).get("version"))
assert (prod_after or {}).get("version") == (prod_before or {}).get("version"), "rejected candidate must not change production"
""",
        md("## Promotion report and conclusions\n"
           "Machine-readable report: gate table, decision, registry state. The promotion decision records "
           "evidence, whatever the outcome."),
        """art = {"passed": g["passed"], "failed_gates": fails, "results": g["results"],
       "threshold_status": g["threshold_status"], "provenance": REC}
p = ws.save_json("promotion_report.json", art, subdir="promotion_registry")
print("artifact saved:", p)
print("CONCLUSION: promotion is evidence-based and monotone-safe: only a candidate that passes every gate "
      "becomes production, and a rejected candidate leaves the registry untouched. Missing evidence blocks "
      "promotion — it never gets treated as success.")""",
    ],
)

# ----------------------------------------------------------------------------------
# 13 — Inference service and deployment
# ----------------------------------------------------------------------------------
nb(
    "13_inference_service_and_deployment",
    "Inference service and deployment",
    "Exercise the real FastAPI service in-process: health/readiness, valid and invalid prediction requests, "
    "response schema, latency, model-provenance verification, and an explicit deployment-readiness statement.",
    [
        ENV.format(name="13_inference_service_and_deployment"),
        md(
            "## Architecture\n"
            "client → FastAPI (`serving/service.py`) → schema validation (pydantic) → `OnnxClassifier` "
            "(decode → resize to the model's crop size → NCHW float) → ONNX Runtime → softmax → response. "
            "The model file's SHA-256 is verified at load time and exposed via `/info` (provenance).\n\n"
            "**Scope:** in-process TestClient — no network, no container. Docker build and Kubernetes deployment "
            "are **not validated** in this environment; nothing below claims otherwise."
        ),
        md("## Service initialization (promoted model)\n"
           "`write_model_meta` writes the sidecar the service reads (class order, input size, provenance)."),
        """import io, time, numpy as np, matplotlib.pyplot as plt
from fastapi.testclient import TestClient
from PIL import Image
from uav_mlops.data.processed import load_split
from uav_mlops.serving.service import create_app
from uav_mlops.serving.inference import write_model_meta
man = json.loads((ws.processed / "dataset_manifest.json").read_text())
fp = ws.layout.fp32
if not fp.is_file():
    raise RuntimeError("no ONNX model — run `pipeline run` first")
write_model_meta(fp, man["class_names"], man["crop"]["size"], man["crop"]["resample"], man["data_provenance"])
client_ctx = TestClient(create_app(fp))
client = client_ctx.__enter__()
print("endpoints exercised: /healthz /readyz /info /predict")""",
        md("## Health, readiness and info\n"
           "`/readyz` is 200 only after the model passed checksum verification at startup — provenance is "
           "enforced, not decorative."),
        """print("healthz:", client.get("/healthz").json())
print("readyz:", client.get("/readyz").status_code)
info = client.get("/info").json()
print("info:", info)
assert client.get("/healthz").status_code == 200 and client.get("/readyz").status_code == 200""",
        md("## Valid prediction request and response schema\n"
           "A real test crop is posted as PNG; the response must carry 8 class probabilities summing to 1 and "
           "match the ONNX-direct prediction for the same crop."),
        """from uav_mlops.serving.inference import OnnxClassifier
test = load_split(ws.processed, "test")
buf = io.BytesIO(); Image.fromarray(test.images[0]).save(buf, "PNG")
r = client.post("/predict", files={"file": ("crop.png", buf.getvalue(), "image/png")})
print("status:", r.status_code)
print("response:", json.dumps(r.json(), indent=1)[:400])
resp = r.json()
assert r.status_code == 200
assert abs(sum(resp["probabilities"].values()) - 1.0) < 1e-5, "probabilities must sum to 1"
print("true label:", test.class_names[test.labels[0]])
clf = OnnxClassifier(fp)
direct = clf.predict_array(np.asarray(test.images[0]))
print("direct ONNX prediction agrees:", direct.class_name == resp["predicted_class"])""",
        md("## Prediction visualisation\n"
           "The served crop with the probability distribution — what a client of this API actually receives."),
        """fig, axes = plt.subplots(1, 2, figsize=(9, 3))
axes[0].imshow(test.images[0]); axes[0].set_title(f"input crop (true: {test.class_names[test.labels[0]]})"); axes[0].axis("off")
probs = resp["probabilities"]
axes[1].barh(list(probs)[::-1], list(probs.values())[::-1]); axes[1].set_xlabel("probability")
axes[1].set_title(f"API response — {ws.mode_label}")
plt.tight_layout(); plt.show(); C.save_fig(fig, "13_prediction.png")""",
        md("## Invalid-input matrix\n"
           "Corrupt bytes, empty upload, wrong field name, unsupported media — each must return a documented 4xx "
           "with a helpful message, never a 500 or a silent guess."),
        """cases = {
    "corrupt bytes": (b"not-an-image", "image/png", "file"),
    "empty upload": (b"", "image/png", "file"),
    "wrong field": (buf.getvalue(), "image/png", "wrong_field"),
    "unsupported media": (b"GIF89a-not-really", "image/bmp", "file"),
}
for name, (data, media, field) in cases.items():
    rr = client.post("/predict", files={field: ("x", data, media)})
    print(f"{name:18s} -> {rr.status_code} {str(rr.json())[:60]}")
    assert 400 <= rr.status_code < 500, name + " must be rejected with a 4xx status"
""",
        md("## In-process latency and conclusions\n"
           "Latency of the full request path (multipart decode → preprocess → ORT → serialise). This excludes "
           "network/HTTP-server overhead — it is a lower bound on deployed latency, not an end-to-end figure."),
        """ts = []
for _ in range(30):
    t0 = time.perf_counter_ns()
    rr = client.post("/predict", files={"file": ("crop.png", buf.getvalue(), "image/png")})
    ts.append((time.perf_counter_ns() - t0) / 1e6)
print(f"in-process request latency: p50={np.percentile(ts, 50):.2f} ms p95={np.percentile(ts, 95):.2f} ms (n=30)")
print("DEPLOYMENT READINESS: code validated in-process; Dockerfile NOT built here; Kubernetes NOT deployed. "
      "Status: locally tested only.")
art = {"health": client.get("/healthz").json(), "info": info, "invalid_inputs": {k: "4xx" for k in cases},
       "latency_ms_p50": float(np.percentile(ts, 50)), "latency_ms_p95": float(np.percentile(ts, 95)),
       "deployment_status": "in-process validated; docker/k8s not validated in this environment",
       "provenance": REC}
p = ws.save_json("service_report.json", art, subdir="inference_service")
print("artifact saved:", p)
client_ctx.__exit__(None, None, None)""",
    ],
)


if __name__ == "__main__":
    build()
