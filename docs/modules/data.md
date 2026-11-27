# Module: `data`

AU-AIR acquisition helpers, annotation parsing, crop generation, video-grouped splitting, checksum manifests and dataset loading.

## Public API

- `parse_annotations`
- `load_annotation_json`
- `build_category_mapping`
- `compute_crop_region`
- `crop_and_resize`
- `group_split`
- `prepare_dataset`
- `audit_annotations`
- `verify_processed`
- `load_split`
- `sha256_file`
- `verify_manifest`
- `CropArrayDataset`

## Behaviour and failure modes

Classes are mapped by name, never by index. Invalid boxes are counted per reason (`non_positive_size`,
`class_index_out_of_range`, `image_missing`, ...) and reported, not dropped silently. Missing images fail unless
`max_missing_image_fraction` allows it. Frames without a video group refuse to split (`PrepareError`); infeasible
class coverage raises `SplitError`. Outputs carry a manifest with SHA-256 hashes, config hash and `data_provenance`.

## Tests

`tests/unit/data` (run `python -m pytest tests/unit/data -q`). `tests/unit/docs/test_module_docs.py` checks that every symbol listed above exists.

## Limits

The annotation schema was written from a third-party description and is NOT VALIDATED against the real file. All tests
use SYNTHETIC data.
