"""Reproduce the fixed 2024 split, including paired uncertainty against the previous networks."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from checkpoint3.benchmark import SEEDS, aggregate, metrics, split_dates
from checkpoint3.models import UNet
from coronal.model import Images, Predictor, build, geometry, normalize
from coronal.train import calibrate, probabilities

METHODS = {
    "local": "SolarNet Local",
    "pyramid": "SolarNet Pyramid",
    "compact": "SolarNet Compact",
    "scale": "SolarNet Scale",
}


def load_models(path: Path, variant: str, seeds: list[int]) -> Predictor:
    models = []
    for seed in seeds:
        ckpt = torch.load(path / f"{variant}_{seed}.pt", map_location="cpu", weights_only=True)
        if ckpt["variant"] != variant or ckpt["seed"] != seed:
            raise ValueError(f"Wrong checkpoint for {variant}/{seed}")
        model = build(variant)
        model.load_state_dict(ckpt["weights"])
        models.append(model.eval())
    predictor = Predictor(models, flip=variant != "compact")
    predictor.eval()
    return predictor


def interval(test: pd.DataFrame, new: str, baseline: str) -> dict[str, Any]:
    by_day = test.groupby(["date", "method"]).iou.mean().unstack()
    delta = (by_day[new] - by_day[baseline]).sort_index()
    if delta.isna().any() or len(delta) != 58:
        raise ValueError("Missing or misaligned test dates")
    days = pd.to_datetime(delta.index)
    groups = (days - days.min()).days // 14
    blocks = [delta.to_numpy()[groups == i] for i in np.unique(groups)]
    rng = np.random.default_rng(42)
    draws = [
        np.concatenate([blocks[b] for b in sample]).mean()
        for sample in rng.integers(len(blocks), size=(5000, len(blocks)))
    ]
    low, high = np.quantile(draws, (0.025, 0.975))
    return dict(
        model=new,
        baseline=baseline,
        delta_iou=delta.mean(),
        low=low,
        high=high,
        blocks=len(blocks),
        wins=(delta > 0).sum(),
        ties=(delta == 0).sum(),
        days=len(delta),
    )


def evaluate(args: argparse.Namespace) -> None:
    with args.data.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    with np.load(args.data) as data:
        dates, disk, rho = data["dates"], data["disk"], data["rho"]
        splits = split_dates(dates)
        val, test = splits["val"], splits["test"]
        if (len(splits["train"]), len(val), len(test)) != (154, 55, 58):
            raise ValueError("Use the original CHASM 2024 file")
        if not np.array_equal(disk, geometry()[0]):
            raise ValueError("Incorrect disk")
        selected = np.concatenate((val, test))
        images = torch.from_numpy(normalize(data["images"][selected], disk)).to(args.device)
        target = data["target"][selected]
    weights = 1 / np.sqrt(np.maximum(1 - rho**2, 0.01))
    result: list[dict[str, Any]] = []
    metadata: dict[str, Any] = {}
    saved: dict[str, Any] = {}
    original = pd.read_csv(args.baseline / "per_day.csv", keep_default_na=False)
    for split in ("val", "test"):
        if sorted(original[original.split == split].date.unique()) != dates[splits[split]].tolist():
            raise ValueError("Baseline from a different time period")

    def record(method: str, scores: Images, threshold: float, seed: str | int = "") -> None:
        pred = (scores >= threshold) & disk
        for split, indices, subset in [
            ("val", val, slice(None, len(val))),
            ("test", test, slice(len(val), None)),
        ]:
            result.extend(
                metrics(
                    pred[subset],
                    target[subset],
                    disk,
                    weights,
                    dates[indices],
                    split,
                    method,
                    seed,
                    threshold,
                )
            )
        key = f"{method}_{seed}" if seed != "" else method
        saved[key] = pred

    for folder in args.runs:
        info = json.loads((folder / "fit.json").read_text())
        if (
            info["data_sha256"] != checksum
            or info["train"] != dates[splits["train"]].tolist()
            or info["validation"] != dates[val].tolist()
        ):
            raise ValueError("Training run or split mismatch")
        metadata[folder.name] = info
        for group in info["ensembles"]:
            variant = group["variant"]
            if group["seeds"] != list(SEEDS):
                raise ValueError("The ×3 comparison requires the three checkpoint 3 seeds")
            name = METHODS[variant]
            scores = []
            for seed in group["seeds"]:
                model = load_models(folder, variant, [seed]).to(args.device)
                score = probabilities(model, images)
                scores.append(score)
                run = next(r for r in info["runs"] if r["seed"] == seed and r["variant"] == variant)
                record(name, score, run["threshold"], seed)
            record(name + " ×3", np.mean(scores, axis=0), group["threshold"])
            print("Evaluated", name, flush=True)

    # Control for the number of models. Use the same calibration rule, without
    # vertical flips the old networks never saw in training.
    scores = []
    for seed in SEEDS:
        ckpt = torch.load(args.baseline / f"U-Net_{seed}.pt", map_location="cpu", weights_only=True)
        net = UNet()
        net.load_state_dict(ckpt["weights"])
        scores.append(probabilities(Predictor([net], flip=False).to(args.device), images))
    avg = np.mean(scores, axis=0)
    threshold = calibrate(avg[: len(val)], target[: len(val)], disk)["threshold"]
    record("U-Net ×3", avg, threshold)
    detail = pd.concat([original, pd.DataFrame(result)], ignore_index=True)
    summary = aggregate(detail)
    test_rows = detail[detail.split == "test"]
    new = ["SolarNet Scale ×3", "SolarNet Compact"]
    paired = [
        interval(test_rows, method, base)
        for method in new
        for base in ["U-Net", "U-Net ×3", "SPoCA EDA", "Logistic"]
    ]
    args.out.mkdir(exist_ok=True, parents=True)
    summary.to_csv(args.out / "metrics.csv", index=False, float_format="%.9f")
    detail.to_csv(args.out / "per_day.csv", index=False, float_format="%.9f")
    pd.DataFrame(paired).to_csv(args.out / "paired.csv", index=False, float_format="%.9f")
    (args.out / "training.json").write_text(json.dumps(metadata, indent=2) + "\n")
    np.savez_compressed(args.out / "masks.npz", dates=dates[selected], **saved)
    print(
        summary[summary.split == "test"]
        .groupby("method")[
            ["mean_iou", "dice", "precision", "recall", "object_f1", "coverage_mae_pp"]
        ]
        .mean()
        .sort_values("mean_iou", ascending=False)
        .round(4)
        .to_string()
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument(
        "--baseline", type=Path, required=True, help="Checkpoint 3 run with weights"
    )
    parser.add_argument("--runs", nargs="+", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    torch.set_num_threads(3)
    evaluate(parser.parse_args())
