"""Chapter 8.5: a minimal image transform pipeline in plain torch, and a reproducible split."""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset, random_split


class ToFloat:
    """uint8 or integer pixels -> float32 in [0, 1]: divide by `scale`, add a channel axis (1, H, W)."""

    def __init__(self, scale: float = 16.0):
        self.scale = scale

    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        return (img.to(torch.float32) / self.scale).unsqueeze(0)


class Normalize:
    """(x - mean) / std with fixed numbers, normally computed on the training split only."""

    def __init__(self, mean: float, std: float):
        self.mean, self.std = mean, std

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std


class RandomShift:
    """Move the picture by up to `max_shift` pixels in each direction; the uncovered border is filled with `fill`."""

    def __init__(self, max_shift: int = 1, fill: float = 0.0, generator: torch.Generator | None = None):
        self.max_shift, self.fill, self.generator = max_shift, fill, generator

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        dy, dx = (int(v) for v in torch.randint(-self.max_shift, self.max_shift + 1, (2,), generator=self.generator))
        out = torch.full_like(x, self.fill)
        H, W = x.shape[-2:]
        out[..., max(dy, 0):H + min(dy, 0), max(dx, 0):W + min(dx, 0)] = \
            x[..., max(-dy, 0):H + min(-dy, 0), max(-dx, 0):W + min(-dx, 0)]
        return out


class Compose:
    """Apply a list of transforms in order."""

    def __init__(self, transforms):
        self.transforms = list(transforms)

    def __call__(self, x):
        for f in self.transforms:
            x = f(x)
        return x


class ImageDataset(Dataset):
    """Images (N, H, W) with labels. `deterministic` transforms always run; `augment` transforms run only when train=True.

    Augmentation lives in __getitem__, so every epoch sees a new random version of each training image,
    while validation and test items are always identical.
    """

    def __init__(self, images, labels, deterministic, augment=(), train: bool = False):
        self.images = torch.as_tensor(images)
        self.labels = torch.as_tensor(labels, dtype=torch.long)
        self.deterministic, self.augment, self.train = deterministic, Compose(augment), train

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, i: int):
        x = self.deterministic(self.images[i])
        if self.train:
            x = self.augment(x)
        return x, self.labels[i]


def split_indices(n: int, fractions=(0.7, 0.15, 0.15), seed: int = 0) -> list[np.ndarray]:
    """Index arrays for train / validation / test from torch.utils.data.random_split with a seeded generator."""
    parts = random_split(range(n), list(fractions), generator=torch.Generator().manual_seed(seed))
    return [np.array(p.indices) for p in parts]
