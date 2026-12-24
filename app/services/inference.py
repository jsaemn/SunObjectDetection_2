"""Inference on co-registered AIA channels in the checkpoint 3 coordinate system."""

import csv
import io
import json
from datetime import UTC, date, datetime
from time import perf_counter
from typing import cast

import numpy as np
import onnxruntime as ort
from numpy.typing import NDArray
from sqlalchemy.orm import Session

from app.config import ASSETS, DATASET, SOLAR, SOURCE, STATIC
from app.db import Inference
from app.schemas import HistoryRow, Info, Model, Network, Observation, Prediction, Scores, Split

Image = NDArray[np.float32]
Mask = NDArray[np.bool_]
MAX_BYTES = 2 * 128 * 128 * 4 + 1024


def read_upload(raw: bytes) -> Image:
    """Check length and shape before reading any array data. Never load pickled objects."""
    stream = io.BytesIO(raw)
    try:
        if np.lib.format.read_magic(stream) != (1, 0):
            raise ValueError
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream, max_header_size=1024)
        if shape != (2, 128, 128) or dtype != np.dtype("<f4") or fortran:
            raise ValueError
        array = np.frombuffer(stream.read(), dtype="<f4").reshape(shape)
    except (ValueError, EOFError, TypeError, SyntaxError, OverflowError, RecursionError) as exc:
        raise ValueError("Нужен файл .npy v1 с массивом float32 (2, 128, 128), C-order") from exc
    if not np.isfinite(array).all():
        raise ValueError("В каналах есть NaN или бесконечность")
    return cast(Image, array)


def channels(image: Image, disk: Mask) -> Image:
    # Same on-disk median and logarithmic clipping as checkpoint3.models.log_channels.
    positive = np.maximum(image, 0)
    scale = np.median(positive[:, disk].astype(np.float64), axis=1)
    if np.any(scale <= 0):
        raise ValueError("Медиана каждого канала на диске должна быть положительной")
    relative = positive.astype(np.float64) / scale[:, None, None]
    return np.where(disk, np.clip(np.log(np.maximum(relative, 0.025)), -3.2, 2.8), 0).astype(
        np.float32
    )


def intensity(plane: Image, disk: Mask) -> list[list[int]]:
    levels = np.clip((plane + 2.25) / 4.2, 0, 1)
    levels[~disk] = 0
    return cast(list[list[int]], np.uint8(levels[::-1] * 255).tolist())


def region_count(mask: Mask) -> int:
    """Connected components with the eight-neighbour rule used in the benchmark."""
    remaining = set(zip(*np.nonzero(mask), strict=True))
    count = 0
    while remaining:
        stack = [remaining.pop()]
        count += 1
        while stack:
            y, x = stack.pop()
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    neighbor = (y + dy, x + dx)
                    if neighbor in remaining:
                        remaining.remove(neighbor)
                        stack.append(neighbor)
    return count


def scores(pred: Mask, true: Mask, weights: Image, disk: Mask, split: Split = "val") -> Scores:
    intersection = np.count_nonzero(pred & true, axis=(1, 2))
    union = np.count_nonzero(pred | true, axis=(1, 2))
    iou = np.divide(intersection, union, out=np.ones(len(pred)), where=union > 0)
    tp = int(intersection.sum())
    found, actual = int(pred.sum()), int(true.sum())
    recall = tp / max(actual, 1)
    area_diff = ((pred.astype(np.float32) - true) * weights).sum(axis=(1, 2))
    return Scores(
        split=split,
        days=len(pred),
        mean_iou=float(iou.mean()),
        dice=2 * tp / max(found + actual, 1),
        precision=tp / max(found, 1),
        recall=recall,
        tss=recall - (found - tp) / max(int(disk.sum()) * len(pred) - actual, 1),
        coverage_mae_pp=float(100 * np.mean(np.abs(area_diff)) / weights[disk].sum()),
    )


class Segmenter:
    def __init__(self) -> None:
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.sessions = {
            net: ort.InferenceSession(
                str(ASSETS / f"{net}.onnx"), options, providers=["CPUExecutionProvider"]
            )
            for net in Network
        }
        with np.load(ASSETS / "observations.npz") as data:
            self.images = data["images"]
            self.target = data["target"]
            self.disk = data["disk"]
            self.weights = 1 / np.sqrt(np.maximum(1 - data["rho"] ** 2, 0.01))
            self.val = np.flatnonzero(data["split"] == "val")
            self.test = {
                date.fromisoformat(day): i
                for i, day in enumerate(data["dates"])
                if data["split"][i] == "test"
            }
        additions = json.loads((ASSETS / "solar.json").read_text())
        self.seeds: dict[Network, list[int]] = {}
        self.defaults: dict[Network, float] = {}
        daily: dict[Network, dict[date, float]] = {net: {} for net in Network}
        by_label = {net.label: net for net in Network}
        for net in Network:
            if net in additions:
                record = additions[net]
                if record["method"] != net.label:
                    raise ValueError(f"Model metadata mismatch for {net}")
                self.defaults[net] = record["threshold"]
                self.seeds[net] = record["seeds"]
            else:
                self.seeds[net] = [13]
        # Only the deployed seed (or declared ensemble) belongs on the timeline.
        with (SOLAR / "per_day.csv").open() as stream:
            for row in csv.DictReader(stream):
                if row["split"] != "test" or row["method"] not in by_label:
                    continue
                net = by_label[row["method"]]
                seed = str(self.seeds[net][0]) if len(self.seeds[net]) == 1 else ""
                if seed == row["seed"]:
                    threshold = round(float(row["threshold"]), 6)
                    if self.defaults.setdefault(net, threshold) != threshold:
                        raise ValueError(f"Inconsistent benchmark threshold for {net}")
                    daily[net][date.fromisoformat(row["date"])] = float(row["iou"])
        if any(set(values) != self.test.keys() for values in daily.values()):
            raise ValueError("Benchmark and archive dates differ")
        meta = json.loads((SOURCE / "chasm_2024.json").read_text())
        timestamps = {row["date"]: row["observation_utc"] for row in meta["included"]}
        observations = []
        for day in self.test:
            times = [datetime.fromisoformat(s).replace(tzinfo=UTC) for s in timestamps[str(day)]]
            high = all((STATIC / "observations" / f"{day}-{w}.webp").exists() for w in (193, 211))
            observations.append(
                Observation(day=day, utc_193=times[0], utc_211=times[1], high_resolution=high)
            )
        self.info = Info(
            description="Сегментация корональных дыр по паре каналов SDO/AIA 193 и 211 Å. Сравнение с контурами NOAA SWPC.",
            dataset=DATASET,
            models=[
                Model(
                    id=n,
                    name=n.label,
                    seed=self.seeds[n][0] if len(self.seeds[n]) == 1 else None,
                    seeds=self.seeds[n],
                    threshold=t,
                    daily_iou=daily[n],
                )
                for n, t in self.defaults.items()
            ],
            observations=observations,
        )

    def mask(self, model: Network, planes: Image, threshold: float) -> Mask:
        output = self.sessions[model].run(["probability"], {"aia": planes[None]})[0]
        return cast(Mask, (output[0] >= threshold) & self.disk)

    def validate(self, model: Network, threshold: float) -> Scores:
        predicted = np.stack(
            [self.mask(model, channels(self.images[i], self.disk), threshold) for i in self.val]
        )
        return scores(predicted, self.target[self.val], self.weights, self.disk)

    def predict(
        self,
        db: Session,
        model: Network,
        threshold: float | None,
        day: date | None,
        raw: bytes | None,
    ) -> tuple[Prediction, Inference]:
        started = perf_counter()
        if day is not None:
            index = self.test[day]
            image, truth = self.images[index], self.target[index]
        elif raw is not None:
            image, truth = read_upload(raw), None
        else:
            raise ValueError("Выберите дату или загрузите снимок")
        cutoff = threshold if threshold is not None else self.defaults[model]
        planes = channels(image, self.disk)
        mask = self.mask(model, planes, cutoff)
        iou, dice, reference = None, None, None
        if truth is not None:
            measured = scores(mask[None], truth[None], self.weights, self.disk, "test")
            iou, dice = measured.mean_iou, measured.dice
            reference = truth[::-1].astype(int).tolist()
        area_pct = float(100 * self.weights[mask].sum() / self.weights[self.disk].sum())
        regions = region_count(mask)
        row = Inference(
            day=day,
            model=model,
            threshold=cutoff,
            area_pct=area_pct,
            iou=iou,
            elapsed_ms=(perf_counter() - started) * 1000,
        )
        db.add(row)
        db.flush()
        result = Prediction(
            **HistoryRow.model_validate(row).model_dump(),
            mask=mask[::-1].astype(int).tolist(),
            reference=reference,
            dice=dice,
            intensity_193=intensity(planes[0], self.disk),
            intensity_211=intensity(planes[1], self.disk),
            regions=regions,
            pixels=int(mask.sum()),
        )
        return result, row
