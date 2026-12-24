from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException, Path, Query
from sqlalchemy import select

from app.api.dependencies import AUTH_ERRORS, DB, Limit, Models, Offset, User
from app.db import Run
from app.schemas import Details, Error, Experiment, Metric, Ranking, Split, Trial
from app.services import research

router = APIRouter(tags=["Исследование"])


@router.get("/experiments", summary="Список запусков, сначала новые")
def experiments(
    db: DB,
    method: Annotated[str | None, Query(min_length=1, max_length=64)] = None,
    kind: Literal["benchmark", "threshold"] | None = None,
    limit: Limit = 30,
    offset: Offset = 0,
) -> list[Experiment]:
    query = select(Run).order_by(Run.id.desc())
    if method:
        query = query.where(Run.method == method)
    if kind:
        query = query.where(Run.kind == kind)
    return [Experiment.model_validate(row) for row in db.scalars(query.offset(offset).limit(limit))]


@router.get(
    "/experiments/{id}/metrics",
    summary="Метрики и кривая обучения",
    responses={404: {"model": Error}},
)
def metrics(id: Annotated[int, Path(ge=1)], db: DB) -> Details:
    row = db.get(Run, id)
    if row is None:
        raise HTTPException(404, "Эксперимент не найден")
    return Details.model_validate(row)


@router.get("/models/compare", summary="Рейтинг методов по одной метрике")
def compare(db: DB, metric: Metric = Metric.mean_iou, split: Split = "test") -> Ranking:
    """Среднее и выборочное стандартное отклонение по seed исходного эксперимента."""
    return research.compare(db, metric, split)


@router.post(
    "/experiments", summary="Проверить порог на валидации", status_code=201, responses=AUTH_ERRORS
)
def create(body: Trial, db: DB, models: Models, user: User) -> Details:
    """Запускает выбранную сеть на 55 датах. Сохраняет отдельный результат без переобучения."""
    return research.new_trial(db, models, body)
