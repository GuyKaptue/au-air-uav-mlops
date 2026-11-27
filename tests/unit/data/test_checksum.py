import hashlib
import json

import pytest

from uav_mlops.data.checksum import (
    ChecksumError,
    atomic_write_text,
    build_manifest,
    load_manifest,
    sha256_bytes,
    sha256_file,
    verify_manifest,
    write_manifest,
)


def test_sha256_matches_hashlib(tmp_path):
    f = tmp_path / "a.bin"
    data = b"x" * 3_000_000  # larger than one read chunk
    f.write_bytes(data)
    assert sha256_file(f) == hashlib.sha256(data).hexdigest()
    assert sha256_bytes(b"abc") == hashlib.sha256(b"abc").hexdigest()


def test_sha256_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        sha256_file(tmp_path / "nope")


def _make_files(tmp_path):
    (tmp_path / "d").mkdir()
    a, b = tmp_path / "a.txt", tmp_path / "d" / "b.txt"
    a.write_text("alpha")
    b.write_text("beta")
    return [a, b]


def test_manifest_roundtrip_and_verify(tmp_path):
    files = _make_files(tmp_path)
    mpath = tmp_path / "m.json"
    manifest = write_manifest(files, tmp_path, mpath)
    assert set(manifest["files"]) == {"a.txt", "d/b.txt"}
    result = verify_manifest(mpath, tmp_path)
    assert result.ok and result.checked == 2


def test_verify_detects_modification_and_missing(tmp_path):
    files = _make_files(tmp_path)
    mpath = tmp_path / "m.json"
    write_manifest(files, tmp_path, mpath)
    files[0].write_text("tampered")
    files[1].unlink()
    result = verify_manifest(mpath, tmp_path)
    assert not result.ok
    assert result.mismatched == ["a.txt"] and result.missing == ["d/b.txt"]
    with pytest.raises(ChecksumError, match="1 missing, 1 mismatched"):
        result.raise_if_failed()


def test_manifest_is_deterministic(tmp_path):
    files = _make_files(tmp_path)
    assert build_manifest(files, tmp_path) == build_manifest(list(reversed(files)), tmp_path)


def test_load_manifest_errors(tmp_path):
    with pytest.raises(ChecksumError, match="not found"):
        load_manifest(tmp_path / "x.json")
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    with pytest.raises(ChecksumError, match="not valid JSON"):
        load_manifest(bad)
    wrong = tmp_path / "wrong.json"
    wrong.write_text(json.dumps({"schema": "other", "files": {}}))
    with pytest.raises(ChecksumError, match="schema"):
        load_manifest(wrong)


def test_atomic_write_leaves_no_temp_files(tmp_path):
    target = tmp_path / "sub" / "f.txt"
    atomic_write_text(target, "hello")
    assert target.read_text() == "hello"
    assert [p.name for p in target.parent.iterdir()] == ["f.txt"]
