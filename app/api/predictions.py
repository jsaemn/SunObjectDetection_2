import io
from datetime import date
from time import perf_counter
from typing import Annotated

import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, Request, Response, UploadFile
from sqlalchemy import select

from app.api.dependencies import AUTH_ERRORS, DB, Limit, Models, Offset, User
from app.db import Inference
from app.schemas import Deleted, Error, HistoryRow, Network, Prediction, Stats
from app.services import research
from app.services.inference import MAX_BYTES

router = APIRouter(tags=["Сегментация"])


@router.get(
    "/observations/{day}",
    summary="Скачать пару AIA для повторной загрузки",
    response_class=Response,
    responses={
        404: {"model": Error},
        200: {
            "content": {
                "application/octet-stream": {"schema": {"type": "string", "format": "binary"}}
            }
        },
    },
)
def download(day: date, models: Models) -> Response:
    if day not in models.test:
        raise HTTPException(404, "В тестовой выборке нет этой даты")
    stream = io.BytesIO()
    np.save(stream, models.images[models.test[day]], allow_pickle=False)
    return Response(
        stream.getvalue(),
        media_type="application/octet-stream",
        headers={"Content-Disposition": f'attachment; filename="aia-{day}.npy"'},
    )


@router.post(
    "/forward",
    response_model=Prediction,
    summary="Сегментировать пару AIA",
    responses={
        400: {"model": Error},
        404: {"model": Error},
        413: {"model": Error},
    },
)
def forward(
    request: Request,
    models: Models,
    db: DB,
    model: Annotated[Network, Form()] = Network.unet,
    threshold: Annotated[float | None, Form(gt=0, lt=1)] = None,
    day: Annotated[date | None, Form(description="Тестовая дата, например 2024-12-07")] = None,
    file: Annotated[
        UploadFile | None, File(description="NPY v1, float32, (2,128,128), C-order")
    ] = None,
) -> Response:
    """Передайте ровно одно поле из day и file. В файле сначала 193 Å, затем 211 Å,
    север снизу. Маска в ответе ориентирована севером вверх. Для своего файла эталона нет.
    """
    if (day is None) == (file is None):
        raise HTTPException(400, "Укажите только дату или только файл")
    if day is not None and day not in models.test:
        raise HTTPException(404, "В тестовой выборке нет этой даты")
    raw = file.file.read(MAX_BYTES + 1) if file else None
    if raw is not None and len(raw) > MAX_BYTES:
        raise HTTPException(413, "Слишком большой файл для пары 128 × 128")
    try:
        result, row = models.predict(db, model, threshold, day, raw)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    response = Response(result.model_dump_json(), media_type="application/json")
    row.response_ms = (perf_counter() - request.state.started) * 1000
    db.commit()
    return response


@router.get("/history", summary="История успешных предсказаний без исходных снимков")
def history(
    db: DB, model: Network | None = None, limit: Limit = 30, offset: Offset = 0
) -> list[HistoryRow]:
    query = select(Inference).order_by(Inference.id.desc())
    if model:
        query = query.where(Inference.model == model)
    return [HistoryRow.model_validate(r) for r in db.scalars(query.offset(offset).limit(limit))]


@router.get("/stats", summary="Статистика времени ответа /forward в миллисекундах")
def stats(db: DB) -> Stats:
    """От поступления запроса до готовности JSON, включая разбор формы и расчёт маски."""
    return research.statistics(db)


@router.delete("/history", summary="Очистить историю предсказаний", responses=AUTH_ERRORS)
def delete_history(db: DB, user: User) -> Deleted:
    return research.clear(db)
