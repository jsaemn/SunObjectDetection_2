"""Load complete benchmark runs once and keep interactive validation trials separate."""

import csv
import json
from collections import defaultdict
from statistics import mean, stdev

import numpy as np
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.config import ASSETS, DATASET, SOLAR, SOURCE
from app.db import Inference, Run
from app.schemas import (
    Comparison,
    Deleted,
    Details,
    Epoch,
    Metric,
    Network,
    Parameters,
    Ranking,
    Scores,
    Split,
    Stats,
    Trial,
)
from app.services.inference import Segmenter


def import_benchmark(db: Session) -> None:
    seen = set(db.scalars(select(Run.source_id)))
    config = json.loads((SOURCE / "config.json").read_text())
    training = json.loads((SOURCE / "training.json").read_text())
    main = {
        (item["method"], item["seed"]): item
        for item in training
        if item["fraction"] == 1 and item["augmentation"] == "none"
    }
    with (SOURCE / "per_day.csv").open() as stream:
        thresholds = {
            (r["method"], int(r["seed"]) if r["seed"] else None): round(float(r["threshold"]), 6)
            for r in csv.DictReader(stream)
            if r["threshold"]
        }
    grouped: defaultdict[tuple[str, int | None], list[Scores]] = defaultdict(list)
    with (SOURCE / "metrics.csv").open() as stream:
        for record in csv.DictReader(stream):
            seed = int(record["seed"]) if record["seed"] else None
            grouped[record["method"], seed].append(Scores.model_validate(record))
    for (method, seed), metrics in grouped.items():
        key = f"ch3:{method}:{seed}"
        if key in seen:
            continue
        training_run = main.get((method, seed), {})
        extra = config["spoca_selected"] if method == "SPoCA enhanced" else {}
        parameters = Parameters(
            seed=seed,
            threshold=thresholds.get((method, seed)),
            best_epoch=training_run.get("epoch"),
            n_train=training_run.get("n_train"),
            augmentation=training_run.get("augmentation"),
            **extra,
        )
        epochs = [Epoch.model_validate(e) for e in training_run.get("history", [])]
        db.add(
            Run(
                source_id=key,
                method=method,
                dataset=DATASET,
                kind="benchmark",
                parameters=parameters.model_dump(),
                metrics=[m.model_dump() for m in metrics],
                epochs=[e.model_dump() for e in epochs],
            )
        )
    # Keep the new experiments separate from the archived checkpoint 3 run.
    solar_config = json.loads((ASSETS / "solar.json").read_text())
    solar_fit = json.loads((SOLAR / "training.json").read_text())["zoom"]
    compact = {r["seed"]: r for r in solar_fit["runs"] if r["variant"] == "compact"}
    grouped.clear()
    with (SOLAR / "metrics.csv").open() as stream:
        for record in csv.DictReader(stream):
            method = record["method"]
            if method not in (Network.compact.label, Network.scale.label):
                continue
            seed = int(record["seed"]) if record["seed"] else None
            grouped[method, seed].append(Scores.model_validate(record))
    for (method, seed), metrics in grouped.items():
        key = f"solar-v1:{method}:{seed}"
        if key in seen:
            continue
        entry = solar_config[Network.compact if seed is not None else Network.scale]
        run = compact[seed] if seed is not None else {}
        parameters = Parameters(
            seed=seed,
            threshold=run.get("threshold", entry["threshold"]),
            best_epoch=run.get("epoch"),
            n_train=entry["n_train"],
            augmentation=entry["augmentation"],
            ensemble=None if seed is not None else ", ".join(map(str, entry["seeds"])),
        )
        db.add(
            Run(
                source_id=key,
                method=method,
                dataset=DATASET,
                kind="benchmark",
                parameters=parameters.model_dump(),
                metrics=[m.model_dump() for m in metrics],
                epochs=[Epoch.model_validate(e).model_dump() for e in run.get("curve", [])],
            )
        )
    db.commit()


def new_trial(db: Session, engine: Segmenter, trial: Trial) -> Details:
    result = engine.validate(trial.model, trial.threshold)
    seeds = engine.seeds[trial.model]
    parameters = Parameters(
        seed=seeds[0] if len(seeds) == 1 else None,
        ensemble=", ".join(map(str, seeds)) if len(seeds) > 1 else None,
        threshold=trial.threshold,
    )
    row = Run(
        method=trial.model.label,
        dataset=DATASET,
        kind="threshold",
        parameters=parameters.model_dump(),
        metrics=[result.model_dump()],
        epochs=[],
    )
    db.add(row)
    db.flush()
    details = Details.model_validate(row)
    db.commit()
    return details


def compare(db: Session, metric: Metric, split: Split) -> Ranking:
    values: defaultdict[str, list[float]] = defaultdict(list)
    sizes: dict[str, int] = {}
    for run in db.scalars(select(Run).where(Run.kind == "benchmark", Run.dataset == DATASET)):
        for score in Details.model_validate(run).metrics:
            if score.split == split:
                values[run.method].append(float(getattr(score, metric.value)))
                sizes[run.method] = score.days
    rows = [
        Comparison(
            method=method,
            runs=len(v),
            days=sizes[method],
            mean=mean(v),
            std=stdev(v) if len(v) > 1 else None,
        )
        for method, v in values.items()
    ]
    higher = metric != Metric.coverage_mae_pp
    rows.sort(key=lambda r: r.mean, reverse=higher)
    return Ranking(metric=metric, split=split, higher_is_better=higher, rows=rows)


def statistics(db: Session) -> Stats:
    times = [t for t in db.scalars(select(Inference.response_ms)) if t is not None]
    if not times:
        return Stats(calls=0, mean_ms=None, p50_ms=None, p95_ms=None, p99_ms=None)
    median, p95, p99 = np.percentile(times, [50, 95, 99])
    return Stats(calls=len(times), mean_ms=mean(times), p50_ms=median, p95_ms=p95, p99_ms=p99)


def clear(db: Session) -> Deleted:
    count = db.connection().execute(delete(Inference)).rowcount
    db.commit()
    return Deleted(deleted=count)
