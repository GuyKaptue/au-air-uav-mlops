import numpy as np
import pytest
import torch

from uav_mlops.data.dataset import CropArrayDataset
from uav_mlops.data.processed import load_split


def test_item_contract(prepared_dir):
    ds = CropArrayDataset(prepared_dir, "train")
    x, y = ds[0]
    assert x.shape == (3, 32, 32) and x.dtype == torch.float32
    assert float(x.min()) >= 0.0 and float(x.max()) <= 1.0
    assert isinstance(y, int) and y == int(load_split(prepared_dir, "train").labels[0])
    assert len(ds) == len(load_split(prepared_dir, "train"))


def test_values_equal_uint8_over_255(prepared_dir):
    ds = CropArrayDataset(prepared_dir, "val")
    raw = np.array(load_split(prepared_dir, "val").images[2])
    x, _ = ds[2]
    np.testing.assert_allclose(x.permute(1, 2, 0).numpy(), raw / 255.0, atol=1e-7)


def test_no_augmentation_is_deterministic(prepared_dir):
    ds = CropArrayDataset(prepared_dir, "val")
    assert torch.equal(ds[1][0], ds[1][0])


def test_augmentation_follows_torch_seed(prepared_dir):
    ds = CropArrayDataset(prepared_dir, "train", augment=True)
    torch.manual_seed(7)
    a = [ds[i][0] for i in range(6)]
    torch.manual_seed(7)
    b = [ds[i][0] for i in range(6)]
    assert all(torch.equal(u, v) for u, v in zip(a, b, strict=True))
    plain = CropArrayDataset(prepared_dir, "train")
    assert any(not torch.equal(a[i], plain[i][0]) for i in range(6))  # augmentation actually changes inputs


def test_perturbation_gets_per_sample_seed(prepared_dir):
    seen = []

    def perturb(arr, seed):
        seen.append(seed)
        return np.zeros_like(arr)

    ds = CropArrayDataset(prepared_dir, "val", perturb=perturb, perturb_seed=100)
    x, _ = ds[3]
    assert seen == [103] and float(x.abs().sum()) == 0.0


def test_augment_and_perturb_are_exclusive(prepared_dir):
    with pytest.raises(ValueError, match="mutually exclusive"):
        CropArrayDataset(prepared_dir, "val", augment=True, perturb=lambda a, s: a)


def test_requires_split_for_directory(prepared_dir):
    with pytest.raises(ValueError, match="split is required"):
        CropArrayDataset(prepared_dir)


def test_index_errors(prepared_dir):
    ds = CropArrayDataset(prepared_dir, "val")
    with pytest.raises(IndexError):
        ds[len(ds)]
    with pytest.raises(IndexError):
        ds[-1]


def test_accepts_preloaded_split_arrays(prepared_dir):
    data = load_split(prepared_dir, "test")
    assert len(CropArrayDataset(data)) == len(data)
