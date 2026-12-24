from datetime import date, datetime
from enum import StrEnum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field


class Network(StrEnum):
    unet = "unet"
    dilated = "dilated"
    compact = "compact"
    scale = "scale"

    @property
    def label(self) -> str:
        return {
            Network.unet: "U-Net",
            Network.dilated: "U-Net dilated",
            Network.compact: "SolarNet Compact",
            Network.scale: "SolarNet Scale ×3",
        }[self]


class Metric(StrEnum):
    mean_iou = "mean_iou"
    dice = "dice"
    precision = "precision"
    recall = "recall"
    tss = "tss"
    object_f1 = "object_f1"
    coverage_mae_pp = "coverage_mae_pp"


Split = Literal["val", "test"]
Threshold = Annotated[float, Field(gt=0, lt=1, description="Порог вероятности внутри диска")]


class Error(BaseModel):
    detail: str


class Token(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_in: int


class Model(BaseModel):
    id: Network
    name: str
    seed: int | None
    seeds: list[int]
    threshold: float
    daily_iou: dict[date, float] = Field(
        description="IoU исходного эксперимента на тестовых датах при пороге модели"
    )


class Observation(BaseModel):
    day: date
    utc_193: datetime
    utc_211: datetime
    high_resolution: bool


class Info(BaseModel):
    description: str
    dataset: str
    models: list[Model]
    observations: list[Observation]


class Health(BaseModel):
    status: Literal["ok"]
    models: int


class Trial(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model: Network
    threshold: Threshold


class Epoch(BaseModel):
    epoch: int
    loss: float
    val_iou: float


class Parameters(BaseModel):
    seed: int | None = None
    threshold: float | None = None
    ensemble: str | None = None
    best_epoch: int | None = None
    n_train: int | None = None
    augmentation: str | None = None
    seed_limit: float | None = None
    grow_limit: float | None = None
    margin: float | None = None


class Experiment(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    method: str
    dataset: str
    kind: Literal["benchmark", "threshold"]
    status: Literal["completed"]
    parameters: Parameters


class Scores(BaseModel):
    split: Split
    days: int
    mean_iou: float
    dice: float
    precision: float
    recall: float
    tss: float
    object_f1: float | None = None
    coverage_mae_pp: float


class Details(Experiment):
    metrics: list[Scores]
    epochs: list[Epoch]


class Comparison(BaseModel):
    method: str
    runs: int
    days: int
    mean: float
    std: float | None


class Ranking(BaseModel):
    metric: Metric
    split: Split
    higher_is_better: bool
    rows: list[Comparison]


class HistoryRow(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    timestamp: datetime
    day: date | None
    model: Network
    threshold: float
    elapsed_ms: float
    area_pct: float
    iou: float | None


class Prediction(HistoryRow):
    mask: list[list[int]] = Field(description="Маска 128 × 128, 1 — дыра. Север в верхней строке.")
    reference: list[list[int]] | None
    intensity_193: list[list[int]] = Field(description="Логарифмическая шкала 0–255 для просмотра")
    intensity_211: list[list[int]]
    regions: int
    dice: float | None
    pixels: int


class Stats(BaseModel):
    calls: int
    mean_ms: float | None
    p50_ms: float | None
    p95_ms: float | None
    p99_ms: float | None


class Deleted(BaseModel):
    deleted: int
