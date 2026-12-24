"""Fit networks and choose thresholds on August and September only."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import platform
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from torch.nn import functional as F

from checkpoint3.benchmark import SEEDS, day_iou, split_dates
from coronal.model import Images, Mask, Predictor, build, geometry, normalize


def data_for_fit(path: Path) -> tuple[Images, Mask, NDArray[np.str_], NDArray[np.str_], Mask]:
    with np.load(path) as data:
        dates = data["dates"]
        if not dates[-1].startswith("2024-"):
            raise ValueError("This benchmark requires 2024 as the final year")
        splits = split_dates(dates)
        train, val = splits["train"], splits["val"]
        if len(train) < 10 or len(val) != 55:
            raise ValueError("Expected the checkpoint 3 validation period")
        disk = data["disk"]
        if not np.array_equal(disk, geometry()[0]):
            raise ValueError("Unexpected disk geometry")
        keep = np.concatenate((train, val))
        x = normalize(data["images"][keep], disk)
        y = data["target"][keep]
        if y.dtype != bool or y.shape != x[:, 0].shape or y[:, ~disk].any():
            raise ValueError("Invalid training labels")
        return x, y, dates[train], dates[val], disk


def augment(
    x: torch.Tensor, y: torch.Tensor, mask: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    # All transforms preserve the centre and the solar axis.
    for dim in (-1, -2):
        flip = torch.rand(len(x), 1, 1, device=x.device) < 0.5
        x = torch.where(flip[:, None], x.flip(dim), x)
        y = torch.where(flip, y.flip(dim), y)
    jitter = torch.randn(len(x), 3, 1, 1, device=x.device)
    contrast = 1.0 + 0.08 * jitter[:, 0:1]
    shift = 0.07 * jitter[:, 1:2]
    band = 0.025 * jitter[:, 2:]
    return (contrast * x + (shift + torch.cat((band, -band), dim=1)) * mask).clamp(-3.2, 2.8), y


def zoom(x: torch.Tensor, y: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # Crop around the disk centre, moving the centre only within the valid support.
    # This grows small training regions without introducing off-disk sensor values.
    b = len(x)
    inverse = 1 / (1 + 0.65 * torch.rand(b, 1, device=x.device) ** 2)
    shift = (torch.rand(b, 2, device=x.device) - 0.5) * (1 - inverse)
    theta = torch.zeros(b, 2, 3, device=x.device)
    theta[:, 0, 0] = theta[:, 1, 1] = inverse[:, 0]
    theta[:, :, 2] = shift
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    images = F.grid_sample(x, grid, align_corners=False)
    labels = F.grid_sample(y[:, None], grid, mode="nearest", align_corners=False)
    return images * mask, labels[:, 0] * mask


def objective(logits: torch.Tensor, truth: torch.Tensor, disk: torch.Tensor) -> torch.Tensor:
    # Per-day Dice preserves small regions. Global Dice also rewards large holes.
    p = logits.sigmoid() * disk
    intersection = (p * truth).sum((-2, -1))
    total = (p + truth).sum((-2, -1))
    daily = ((2 * intersection + 1) / (total + 1)).mean()
    global_dice = (2 * intersection.sum() + 1) / (total.sum() + 1)
    bce = F.binary_cross_entropy_with_logits(logits, truth, reduction="none")
    return (
        (bce * disk).sum() / (len(logits) * disk.sum())
        + 0.5 * (1 - daily)
        + 0.25 * (1 - global_dice)
    )


def probabilities(model: torch.nn.Module, images: torch.Tensor, batch: int = 12) -> Images:
    with torch.inference_mode():
        model.eval()
        return np.asarray(
            torch.cat([model(x) for x in images.split(batch)]).cpu().numpy(), dtype=np.float32
        )


def calibrate(scores: Images, target: Mask, disk: Mask) -> dict[str, float]:
    grid = np.arange(5, 96, 2) / 100
    ious = np.array([day_iou(scores >= t, target, disk).mean() for t in grid])
    # Prefer broad optima over a lucky cutoff on one day.
    smoothed = np.convolve(ious, [0.25, 0.5, 0.25], "valid")
    i = int(smoothed.argmax()) + 1
    return dict(threshold=float(grid[i]), val_iou=float(ious[i]), selection=float(smoothed[i - 1]))


def fit(
    variant: str,
    seed: int,
    x: torch.Tensor,
    y: torch.Tensor,
    mask: torch.Tensor,
    n: int,
    val_y: Mask,
    disk: Mask,
    args: argparse.Namespace,
) -> tuple[dict[str, Any], Images]:
    start = perf_counter()
    torch.manual_seed(seed)
    net = build(variant).to(x.device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=0.00015)
    best = None
    curve = []
    for epoch in range(1, args.epochs + 1):
        net.train()
        losses = []
        order = torch.randperm(n, device=x.device)
        for indices in order.split(args.batch):
            inputs, labels = augment(x[indices], y[indices], mask)
            if variant in ("compact", "scale"):
                inputs, labels = zoom(inputs, labels, mask)
            opt.zero_grad(set_to_none=True)
            loss = objective(net(inputs), labels, mask)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 3.0)
            opt.step()
            losses.append(loss.detach())
        schedule.step()
        if epoch % 2 and epoch != args.epochs:
            continue
        scores = probabilities(net, x[n:]).astype(np.float32)
        row = dict(
            epoch=epoch,
            loss=float(torch.stack(losses).mean()),
            **calibrate(torch.from_numpy(scores).sigmoid().numpy(), val_y, disk),
        )
        curve.append(row)
        if best is None or row["selection"] > best[0]:
            best = row["selection"], epoch, copy.deepcopy(net.state_dict())
    if best is None:
        raise ValueError("At least one epoch is required")
    net.load_state_dict(best[2])
    scores = probabilities(Predictor([net], flip=variant != "compact"), x[n:])
    metrics = calibrate(scores, val_y, disk)
    name = f"{variant}_{seed}"
    torch.save(
        dict(variant=variant, seed=seed, epoch=best[1], weights=net.cpu().state_dict(), **metrics),
        args.out / f"{name}.pt",
    )
    run = dict(
        seed=seed,
        variant=variant,
        epoch=best[1],
        params=sum(p.numel() for p in net.parameters()),
        seconds=round(perf_counter() - start, 2),
        **metrics,
    )
    print(run, flush=True)
    return run | {"curve": curve}, scores


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=32)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--variants", nargs="+", default=["local", "pyramid"])
    args = parser.parse_args()
    if args.batch < 1 or args.epochs < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Choose positive epochs, a positive batch size and distinct seeds")
    args.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    images, labels, train, val, disk = data_for_fit(args.data)
    device = torch.device(args.device)
    x = torch.from_numpy(images).to(device)
    y = torch.tensor(labels, dtype=torch.float32, device=device)
    mask = torch.tensor(disk, dtype=torch.float32, device=device)
    with args.data.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    info: dict[str, Any] = dict(
        data_sha256=checksum,
        train=train.tolist(),
        validation=val.tolist(),
        gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        job=os.getenv("SLURM_JOB_ID"),
        python=platform.python_version(),
        torch=torch.__version__,
        numpy=np.__version__,
        epochs=args.epochs,
        batch=args.batch,
        runs=[],
        ensembles=[],
    )
    print(info["gpu"], "train", len(train), "validation", len(val))
    for variant in args.variants:
        results = []
        for seed in args.seeds:
            run, scores = fit(
                variant, seed, x, y, mask, len(train), labels[len(train) :], disk, args
            )
            info["runs"].append(run)
            results.append(scores)
        ensemble = dict(
            variant=variant,
            seeds=args.seeds,
            **calibrate(np.mean(results, axis=0), labels[len(train) :], disk),
        )
        print("ensemble", ensemble)
        info["ensembles"].append(ensemble)
        (args.out / "fit.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    main()
