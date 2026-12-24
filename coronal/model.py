"""Segment co-registered AIA images on the 128 px CHASM grid."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn
from torch.nn import functional as F

Mask = NDArray[np.bool_]
Images = NDArray[np.float32]


def geometry() -> tuple[Mask, NDArray[np.float64], NDArray[np.float64]]:
    axis = (np.arange(128) - 63.5) / 57.6
    y, x = np.meshgrid(axis, axis, indexing="ij")
    r = np.hypot(x, y)
    return r <= 0.93, r, y


def normalize(images: Images, disk: Mask) -> Images:
    """Apply the same per-image scaling as the deployed API."""
    if images.ndim != 4 or images.shape[1:] != (2, 128, 128) or not np.isfinite(images).all():
        raise ValueError("Expected finite AIA 193/211 pairs with shape (N, 2, 128, 128)")
    result = np.zeros_like(images, dtype=np.float32)
    for i, image in enumerate(images):
        values = np.maximum(image[:, disk], 0).astype(np.float64)
        scale = np.median(values, axis=1, keepdims=True)
        if (scale <= 0).any():
            raise ValueError("Each AIA band must have positive on-disk median")
        result[i][:, disk] = np.clip(np.log(np.maximum(values / scale, 0.025)), -3.2, 2.8)
    return result


class SolarFeatures(nn.Module):
    """Retain local EUV contrast without mixing off-disk zeros into averages."""

    def __init__(self) -> None:
        super().__init__()
        disk, r, y = geometry()
        grid = np.stack((disk, r**2 * disk, abs(y) * disk)).astype(np.float32)
        self.register_buffer("grid", torch.from_numpy(grid)[None])
        for k in (5, 15):
            fraction = F.avg_pool2d(self.grid[:, :1], k, 1, k // 2)
            self.register_buffer(f"scale{k}", self.grid[:, :1] / fraction.clamp_min(1e-4))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = x[:, :1], x[:, 1:2]
        avg = (a + b) / 2
        core = F.avg_pool2d(avg, 5, 1, 2) * self.scale5
        halo = F.avg_pool2d(avg, 15, 1, 7) * self.scale15
        grid = self.grid.expand(x.shape[0], -1, -1, -1)
        return torch.cat((a, b, (b - a) * 3, core, halo, grid), dim=1)


def conv(n: int, m: int, d: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(n, m, 3, dilation=d, padding=d, bias=False),
        nn.BatchNorm2d(m),
        nn.SiLU(),
    )


class Residual(nn.Module):
    def __init__(self, width: int, dilation: int = 1) -> None:
        super().__init__()
        self.branch = nn.Sequential(
            conv(width, width, dilation),
            nn.Conv2d(width, width, 3, padding=1, bias=False),
            nn.BatchNorm2d(width),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(x + self.branch(x))


class CompactNet(nn.Module):
    """Learn the contextual part of the mask at half resolution."""

    def __init__(self) -> None:
        super().__init__()
        disk, r, _ = geometry()
        grid = np.stack((disk, r**2 * disk)).astype(np.float32)
        self.register_buffer("grid", torch.from_numpy(grid)[None])
        self.encoder = nn.Sequential(
            nn.AvgPool2d(2),
            conv(5, 16),
            Residual(16),
            Residual(16, 2),
            Residual(16),
            nn.Conv2d(16, 4, 1),
        )
        self.head = nn.Sequential(conv(9, 8), nn.Conv2d(8, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ratio = (x[:, 1:] - x[:, :1]) * 3
        inputs = torch.cat((x, ratio, self.grid.expand(x.shape[0], -1, -1, -1)), dim=1)
        context = F.interpolate(
            self.encoder(inputs), scale_factor=2, mode="bilinear", align_corners=False
        )
        return self.head(torch.cat((inputs, context), dim=1)).squeeze(1)


def build(variant: str) -> nn.Module:
    if variant == "compact":
        return CompactNet()
    if variant == "scale":
        return SolarNet("pyramid")
    return SolarNet(variant)


class SolarNet(nn.Module):
    """A residual encoder with a full-resolution head and optional spatial pyramid."""

    def __init__(self, variant: str = "pyramid") -> None:
        super().__init__()
        if variant not in {"pyramid", "local"}:
            raise ValueError(variant)
        self.features = SolarFeatures()
        self.stem = nn.Sequential(conv(8, 16), Residual(16))
        self.pyramid = variant == "pyramid"
        if self.pyramid:
            self.mid = nn.Sequential(nn.AvgPool2d(2), conv(16, 32), Residual(32))
            self.low = nn.Sequential(nn.AvgPool2d(2), conv(32, 48), Residual(48), Residual(48, 2))
            self.fuse = nn.Sequential(conv(48 + 32, 24), nn.Dropout2d(0.1))
        else:
            self.local = nn.Sequential(Residual(16, 2), Residual(16, 3), conv(16, 24))
        self.head = nn.Sequential(conv(16 + 24, 16), nn.Conv2d(16, 1, 1))

    @staticmethod
    def up(x: torch.Tensor) -> torch.Tensor:
        return F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        fine = self.stem(self.features(x))
        if self.pyramid:
            mid = self.mid(fine)
            low = self.low(mid)
            context = self.up(self.fuse(torch.cat((mid, self.up(low)), dim=1)))
        else:
            context = self.local(fine)
        return self.head(torch.cat((fine, context), dim=1)).squeeze(1)


class Predictor(nn.Module):
    """Average probabilities in the original coordinates across flips and seeds."""

    def __init__(self, models: Sequence[nn.Module], flip: bool = True) -> None:
        super().__init__()
        self.models = nn.ModuleList(models)
        self.flip = flip

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.flip:
            return torch.stack([model(x).sigmoid() for model in self.models]).mean(0)
        transforms = ((), (-1,), (-2,), (-2, -1))
        views = torch.cat([x.flip(dims) if dims else x for dims in transforms])
        scores = torch.stack([model(views).sigmoid() for model in self.models]).mean(0)
        aligned = [
            s.flip(dims) if dims else s for s, dims in zip(scores.chunk(4), transforms, strict=True)
        ]
        return torch.stack(aligned).mean(0)
