"""Classical and convolutional coronal-hole segmentation models."""
from __future__ import annotations

import numpy as np
import torch
from scipy import ndimage as ndi
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn import functional as F

from spoca import candidate_mask, remove_small, segment


def relative_channels(image, disk):
    image = np.maximum(image, 0)
    scale = np.median(image[:, disk], axis=1)
    return image / scale[:, None, None]


def legacy_spoca(image, disk):
    # Match the EDA settings. A 128px standardized disk has a different angular
    # pixel area than the 256px Mark input. Rescale 35 pixels by that area ratio.
    size = image.shape[-1]
    minimum = max(1, round(35 * (size * .45 / 100) ** 2))
    # Existing EDA uses this same area in both filtering passes.
    result = segment(image[0], mask=disk, method='spoca2', eta_scale=.01,
                     min_area=minimum, max_iter=120, opening_radius=1, closing_radius=1)
    return candidate_mask(result['ch_mask'], *image, disk, minimum=minimum)


def smooth_on_disk(plane, disk, sigma):
    return (ndi.gaussian_filter(np.where(disk, plane, 0), sigma) /
            np.maximum(ndi.gaussian_filter(disk.astype(np.float32), sigma), 1e-6))


def radial_normalize(image, disk, rho):
    relative = relative_channels(image, disk)
    edges = np.linspace(0, .94, 13)
    centers = (edges[:-1] + edges[1:]) / 2
    corrected = []
    for plane in relative:
        profile = [np.median(plane[disk & (rho >= left) & (rho < right)])
                   for left, right in zip(edges[:-1], edges[1:])]
        baseline = np.interp(rho, centers, ndi.gaussian_filter1d(profile, 1.0))
        corrected.append(plane / np.clip(baseline, .60, 1.60))
    return np.stack(corrected)


def spoca_scores(image, disk, rho):
    corrected = radial_normalize(image, disk, rho)
    result = segment(corrected.transpose(1, 2, 0), mask=disk, method='spoca2', eta_scale=.01,
                     min_area=1, max_iter=90, opening_radius=0, closing_radius=0)
    log_u = np.log(np.maximum(result['membership'], 1e-30))
    contrast = log_u[0] - np.max(log_u[1:], axis=0)
    darkness = np.sqrt(np.maximum(corrected[0], 0) * np.maximum(corrected[1], 0))
    return contrast, darkness


def refined_spoca(scores, disk, seed_limit, grow_limit, margin):
    contrast, darkness = scores
    seed = disk & (contrast >= margin) & (darkness <= seed_limit)
    support = disk & (darkness <= grow_limit)
    region = ndi.binary_propagation(seed, mask=support, structure=np.ones((3, 3)))
    region = ndi.binary_closing(region) & disk
    minimum = max(2, round(8 * (disk.shape[0] / 128) ** 2))
    return remove_small(region, minimum)


def log_channels(image, disk):
    relative = relative_channels(image, disk)
    return np.where(disk, np.clip(np.log(np.maximum(relative, .025)), -3.2, 2.8), 0).astype(np.float32)


def pixel_features(image, disk, rho):
    a, b = log_channels(image, disk)
    local = [smooth_on_disk(plane, disk, sigma) for plane in (a, b) for sigma in (1.5, 5)]
    gradient = ndi.gaussian_gradient_magnitude(a, 1.5)
    return np.stack([a, b, a - b, rho, *local, a - local[1], gradient], axis=-1)


def fit_linear(images, targets, disk, rho, indices):
    rng = np.random.default_rng(42)
    pixels = np.flatnonzero(disk)
    x, y = [], []
    for i in indices:
        selected = rng.choice(pixels, min(1800, len(pixels)), replace=False)
        x.append(pixel_features(images[i], disk, rho).reshape(disk.size, -1)[selected])
        y.append(targets[i].ravel()[selected])
    features, labels = np.concatenate(x), np.concatenate(y)
    model = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=250))
    return model.fit(features, labels)


def predict_linear(model, image, disk, rho):
    scores = np.zeros(disk.shape, dtype=np.float32)
    scores[disk] = model.predict_proba(pixel_features(image, disk, rho)[disk])[:, 1]
    return scores


class ConvBlock(nn.Sequential):
    def __init__(self, c_in, c_out, dilation=1):
        super().__init__(
            nn.Conv2d(c_in, c_out, 3, padding=dilation, dilation=dilation, bias=False),
            nn.GroupNorm(4, c_out), nn.SiLU(),
            nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
            nn.GroupNorm(4, c_out), nn.SiLU(),
        )


class UNet(nn.Module):
    """Three downsampling steps and skip connections. Two physical input bands."""

    def __init__(self, width=16, context=False):
        super().__init__()
        self.context = context
        channels = [width, width * 2, width * 4, width * 8]
        self.down = nn.ModuleList(ConvBlock(a, b) for a, b in zip([2, *channels], channels))
        if context:
            deep = channels[-1]
            self.context_branches = nn.ModuleList(ConvBlock(deep, deep // 4, d) for d in (1, 2, 4))
            self.mix = nn.Conv2d(3 * (deep // 4), deep, 1, bias=False)
        self.up = nn.ModuleList(ConvBlock(a + b, b) for a, b in zip(channels[:0:-1], channels[-2::-1]))
        self.head = nn.Conv2d(width, 1, 1)

    def forward(self, image):
        skips = []
        h = image
        for layer in self.down[:-1]:
            h = layer(h)
            skips.append(h)
            h = F.max_pool2d(h, 2)
        h = self.down[-1](h)
        if self.context:
            h = h + self.mix(torch.cat([layer(h) for layer in self.context_branches], dim=1))
        for layer, skip in zip(self.up, reversed(skips)):
            h = F.interpolate(h, size=skip.shape[-2:], mode='bilinear', align_corners=False)
            h = layer(torch.cat((h, skip), dim=1))
        return self.head(h).squeeze(1)
