import json
import shutil

import numpy as np
import pytest

from uav_mlops.data.processed import (
    MANIFEST_NAME,
    ProcessedDatasetError,
    load_dataset_manifest,
    load_split,
    verify_processed,
)


def test_load_split_shapes_and_types(prepared_dir):
    data = load_split(prepared_dir, "val")
    assert data.images.dtype == np.uint8 and data.labels.dtype == np.int64
    assert len(data) == data.images.shape[0] and data.image_size == 32
    assert len(data.meta()) == len(data)
    assert data.class_names[0] == "human"


def test_load_split_mmap_is_read_only(prepared_dir):
    data = load_split(prepared_dir, "val")
    assert isinstance(data.images, np.memmap) and not data.images.flags.writeable
    eager = load_split(prepared_dir, "val", mmap=False)
    assert not isinstance(eager.images, np.memmap)


def test_unknown_split(prepared_dir):
    with pytest.raises(ProcessedDatasetError, match="Unknown split"):
        load_split(prepared_dir, "holdout")


def test_missing_manifest(tmp_path):
    with pytest.raises(ProcessedDatasetError, match="dataset prepare"):
        load_dataset_manifest(tmp_path)


def test_bad_manifest_schema_and_json(tmp_path):
    (tmp_path / MANIFEST_NAME).write_text("{oops")
    with pytest.raises(ProcessedDatasetError, match="not valid JSON"):
        load_dataset_manifest(tmp_path)
    (tmp_path / MANIFEST_NAME).write_text(json.dumps({"schema": "x"}))
    with pytest.raises(ProcessedDatasetError, match="schema"):
        load_dataset_manifest(tmp_path)


def test_missing_array_file_and_count_mismatch(tmp_path, prepared_dir):
    d = tmp_path / "d"
    shutil.copytree(prepared_dir, d)
    (d / "test_labels.npy").unlink()
    with pytest.raises(ProcessedDatasetError, match="Missing processed file"):
        load_split(d, "test")
    np.save(d / "test_labels.npy", np.zeros(3, dtype=np.int16))
    with pytest.raises(ProcessedDatasetError, match="images vs"):
        load_split(d, "test")


def test_verify_on_load_blocks_corrupted_data(tmp_path, prepared_dir):
    d = tmp_path / "d"
    shutil.copytree(prepared_dir, d)
    with (d / "train_meta.jsonl").open("a") as fh:
        fh.write("\n")
    assert not verify_processed(d).ok
    with pytest.raises(Exception, match="Checksum verification failed"):
        load_split(d, "train", verify=True)
    assert len(load_split(d, "train", verify=False)) > 0  # opt-out is explicit


def test_meta_row_count_mismatch_detected(tmp_path, prepared_dir):
    d = tmp_path / "d"
    shutil.copytree(prepared_dir, d)
    lines = (d / "val_meta.jsonl").read_text().splitlines()
    (d / "val_meta.jsonl").write_text("\n".join(lines[:-1]) + "\n")
    with pytest.raises(ProcessedDatasetError, match="meta rows"):
        load_split(d, "val").meta()
