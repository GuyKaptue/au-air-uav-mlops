"""PyTorch ``Dataset`` over prepared crop arrays (training extras required)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from uav_mlops.data.augmentation import AugmentSpec, augment_image
from uav_mlops.data.preprocess import to_model_input
from uav_mlops.data.processed import SplitArrays, load_split

Perturbation = Callable[[np.ndarray, int], np.ndarray]


class CropArrayDataset(Dataset):
    """Returns ``(float32 CHW in [0,1], int label)``.

    ``augment`` (training only) applies random transforms from :mod:`uav_mlops.data.augmentation`, drawn from the
    torch RNG so it follows DataLoader worker seeding. It accepts ``True``/``False`` or a mapping of transform
    strengths; ``False`` (and every validation/test loader) leaves pixels untouched. ``perturb`` is an optional
    deterministic image perturbation ``f(uint8 HWC, seed) -> uint8 HWC`` (see ``evaluation.sim_conditions``); the
    per-sample seed is ``perturb_seed + index`` so evaluation is reproducible and independent of batching.
    """

    def __init__(
        self,
        data: SplitArrays | str | Path,
        split: str | None = None,
        augment: bool | dict | None = False,
        perturb: Perturbation | None = None,
        perturb_seed: int = 0,
    ) -> None:
        if isinstance(data, SplitArrays):
            self.data = data
        else:
            if split is None:
                raise ValueError("split is required when data is a directory")
            self.data = load_split(data, split)
        self.augment_spec = AugmentSpec.from_config(augment)
        if self.augment_spec.enabled and perturb is not None:
            raise ValueError("augment and perturb are mutually exclusive")
        self.augment = self.augment_spec.enabled
        self.perturb = perturb
        self.perturb_seed = perturb_seed

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        if not 0 <= idx < len(self):
            raise IndexError(idx)
        pixels = np.array(self.data.images[idx])  # copy out of the memmap
        if self.perturb is not None:
            pixels = self.perturb(pixels, self.perturb_seed + idx)
        x = torch.from_numpy(to_model_input(pixels)[0])
        if self.augment_spec.enabled:
            x = augment_image(x, self.augment_spec)
        return x, int(self.data.labels[idx])
