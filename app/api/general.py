import hmac
from datetime import UTC, datetime, timedelta
from typing import Annotated

import jwt
from fastapi import APIRouter, Depends, HTTPException, Response
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError

from app.api.dependencies import DB, Config, Models, unauthorized
from app.db import Run
from app.schemas import Error, Health, Info, Model, Token

router = APIRouter(tags=["Сервис"])


@router.get("/info", summary="Описание исследования, модели и даты теста")
def info(models: Models) -> Info:
    return models.info


@router.get("/models", summary="Доступные веса и пороги по умолчанию")
def networks(models: Models) -> list[Model]:
    return models.info.models


@router.get(
    "/health", summary="Проверить БД и загруженные модели", responses={503: {"model": Error}}
)
def health(db: DB, models: Models) -> Health:
    try:
        if not db.scalar(select(Run.id).where(Run.kind == "benchmark").limit(1)):
            raise HTTPException(503, "Нет результатов экспериментов")
    except SQLAlchemyError as exc:
        raise HTTPException(503, "База данных недоступна") from exc
    return Health(status="ok", models=len(models.sessions))


@router.post("/token", summary="Вход исследователя", responses={401: {"model": Error}})
def login(
    form: Annotated[OAuth2PasswordRequestForm, Depends()], config: Config, response: Response
) -> Token:
    """Передайте username и password из .env в форме или нажмите Authorize в Swagger."""
    user_ok = hmac.compare_digest(form.username.encode(), config.admin_user.encode())
    password_ok = hmac.compare_digest(
        form.password.encode(), config.admin_password.get_secret_value().encode()
    )
    if not (user_ok and password_ok):
        raise unauthorized()
    now = datetime.now(UTC)
    token = jwt.encode(
        {
            "iss": "solar",
            "sub": config.admin_user,
            "role": "researcher",
            "iat": now,
            "exp": now + timedelta(minutes=config.token_minutes),
        },
        config.jwt_secret.get_secret_value(),
        algorithm="HS256",
    )
    response.headers["Cache-Control"] = "no-store"
    return Token(access_token=token, expires_in=config.token_minutes * 60)
