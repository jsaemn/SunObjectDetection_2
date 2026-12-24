from collections.abc import Iterator
from typing import Annotated, cast

import jwt
from fastapi import Depends, HTTPException, Query, Request
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy.orm import Session

from app.config import Settings
from app.services.inference import Segmenter

bearer = OAuth2PasswordBearer(tokenUrl="/token", description="Логин и пароль задаются в .env")


def settings(request: Request) -> Settings:
    return cast(Settings, request.app.state.settings)


def connection(request: Request) -> Iterator[Session]:
    with Session(request.app.state.engine) as db:
        yield db


def segmenter(request: Request) -> Segmenter:
    return cast(Segmenter, request.app.state.segmenter)


DB = Annotated[Session, Depends(connection)]
Models = Annotated[Segmenter, Depends(segmenter)]
Config = Annotated[Settings, Depends(settings)]
AUTH_ERRORS: dict[int | str, dict[str, str]] = {
    401: {"description": "Сначала получите действующий токен через /token"},
    403: {"description": "Недостаточно прав"},
}


def unauthorized() -> HTTPException:
    return HTTPException(
        401, "Неверные учётные данные или токен", headers={"WWW-Authenticate": "Bearer"}
    )


def researcher(token: Annotated[str, Depends(bearer)], config: Config) -> str:
    try:
        payload = jwt.decode(
            token,
            config.jwt_secret.get_secret_value(),
            algorithms=["HS256"],
            issuer="solar",
            options={"require": ["sub", "exp", "iat", "iss"]},
        )
    except (jwt.InvalidTokenError, TypeError, ValueError) as exc:
        raise unauthorized() from exc
    if payload["sub"] != config.admin_user or payload.get("role") != "researcher":
        raise HTTPException(403, "Требуется роль исследователя")
    return config.admin_user


User = Annotated[str, Depends(researcher)]
Limit = Annotated[int, Query(ge=1, le=100)]
Offset = Annotated[int, Query(ge=0)]
