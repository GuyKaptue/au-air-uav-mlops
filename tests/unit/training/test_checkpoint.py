import pytest
import torch

from uav_mlops.data.checksum import sha256_file
from uav_mlops.training.checkpoint import CheckpointError, load_checkpoint, save_checkpoint


def _state():
    return {"model_state": {"w": torch.arange(4.0)}, "model_config": {"name": "x"}, "epoch": 3}


def test_roundtrip_and_sidecar(tmp_path):
    digest = save_checkpoint(tmp_path / "m.pt", _state())
    assert digest == sha256_file(tmp_path / "m.pt")
    assert (tmp_path / "m.pt.sha256").is_file() and not list(tmp_path.glob("*.tmp"))
    st = load_checkpoint(tmp_path / "m.pt")
    assert st["epoch"] == 3 and torch.equal(st["model_state"]["w"], torch.arange(4.0))


def test_tampering_detected(tmp_path):
    save_checkpoint(tmp_path / "m.pt", _state())
    with (tmp_path / "m.pt").open("ab") as fh:
        fh.write(b"\0")
    with pytest.raises(CheckpointError, match="Checksum mismatch"):
        load_checkpoint(tmp_path / "m.pt")


def test_missing_sidecar_requires_explicit_opt_out(tmp_path):
    save_checkpoint(tmp_path / "m.pt", _state())
    (tmp_path / "m.pt.sha256").unlink()
    with pytest.raises(CheckpointError, match="sidecar"):
        load_checkpoint(tmp_path / "m.pt")
    assert load_checkpoint(tmp_path / "m.pt", verify=False)["epoch"] == 3


def test_missing_file_corrupt_file_and_wrong_schema(tmp_path):
    with pytest.raises(CheckpointError, match="not found"):
        load_checkpoint(tmp_path / "none.pt")
    (tmp_path / "junk.pt").write_bytes(b"not a checkpoint")
    with pytest.raises(CheckpointError, match="Cannot read"):
        load_checkpoint(tmp_path / "junk.pt", verify=False)
    torch.save({"hello": 1}, tmp_path / "other.pt")
    with pytest.raises(CheckpointError, match="not a"):
        load_checkpoint(tmp_path / "other.pt", verify=False)


def test_required_keys_enforced(tmp_path):
    with pytest.raises(CheckpointError, match="model_config"):
        save_checkpoint(tmp_path / "m.pt", {"model_state": {}})
