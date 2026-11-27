# AU-AIR: what to download and where to put it

No AU-AIR file was available when this repository was built. Until you place the files below, every dataset-derived
result is `NOT MEASURED` and the real-schema audit is `NOT VALIDATED`. Nothing in this repository fabricates them.

## 1. Obtain the files

Source: the dataset page <https://bozcani.github.io/auairdataset> (Bozcan & Kayacan, ICRA 2020,
DOI 10.1109/ICRA40945.2020.9196845). The page lists two downloads; exact file names are not stated in the page text,
so use whatever the links give you:

| What | Approx. size | Needed |
|---|---|---|
| Annotation file (JSON, or a ZIP containing it) | ~3.9 MB | yes |
| Extracted video frames (JPEG) | ~2.2 GB | yes |

The official API repository (github.com/bozcani/auairdataset) could not be reached during the build, so its file
layout is unverified.

## 2. Place them

```text
au-air-uav-mlops/
└── data/
    └── raw/
        ├── annotations.json        # or annotations.zip (a .zip holding the JSON also works)
        └── images/
            ├── <14-digit-timestamp>_<frame>.jpg
            └── ...                 # all frames, flat, no sub-folders
```

If your files are named differently or live elsewhere, either rename them or pass paths explicitly:

```bash
python -m uav_mlops.cli dataset audit   --annotations /path/to/annotations.zip --images /path/to/images
python -m uav_mlops.cli dataset prepare --annotations /path/to/annotations.zip --images /path/to/images
```

(`make dataset-audit ANN=... IMG=...` does the same.) Defaults come from `configs/dataset.yaml`.

## 3. Check, in this order

1. `python -m uav_mlops.cli dataset audit` : measures frame/instance counts, class names, image sizes, and the
   `licenses` block, and writes `outputs/metrics/dataset_audit.json`. Compare with the documented 32,823 frames and 132,034
   instances. A mismatch (the real file has 132,031 boxes) is reported, not hidden.
2. `python -m uav_mlops.cli dataset prepare` : crops objects, assigns video-grouped splits, writes
   `data/processed/` and a manifest with SHA-256 checksums.
3. `python -m uav_mlops.cli dataset verify` : re-hashes the processed files.
4. `python -m uav_mlops.cli pipeline run` then `reports`.

## 4. Things the audit may expose that the code cannot know yet

- **Annotation schema.** The parser was written against a third-party description (keys such as `image_name`,
  `image_width:` with a stray colon, `bbox` with `left/top/width/height/class`). If the real file differs, `prepare`
  fails with a message naming the missing key. Send that message; do not edit data to fit.
- **Video grouping.** Splits group frames by the 14-digit timestamp in the image file name (optionally after a `frame_` prefix) (`dataset.grouping.regex`).
  If real names differ, `prepare` refuses to split rather than falling back to random frames.
- **Class coverage.** With only 8 source videos, a split may lack a class. The splitter then fails loudly.
- **License.** The pages say CC-BY, but the `licenses` block in the real annotation file lists CC BY-NC-SA 2.0 and CC BY-NC 2.0 (non-commercial). Treat the data as non-commercial and attribute Bozcan & Kayacan (ICRA 2020).
- **Already verified on the real annotation file** (`docs/research/real_annotation_audit.md`): schema, 32,823 frames, 132,031 boxes, and grouping regex `^(?:frame_)?(\d{14})` giving 8 videos. Only the frames are still needed.

## 5. Never commit the data

`data/raw/`, `data/processed/` and `outputs/` are in `.gitignore`.
