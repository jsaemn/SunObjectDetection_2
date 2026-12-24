from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from time import perf_counter

from fastapi import FastAPI, Request, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy.orm import Session
from starlette.middleware.base import RequestResponseEndpoint

from app.api import experiments, general, predictions
from app.config import STATIC, Settings
from app.db import connect
from app.services.inference import Segmenter
from app.services.research import import_benchmark


def create_app(settings: Settings | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        config = settings or Settings()
        engine = connect(config.database_url)
        try:
            app.state.settings = config
            app.state.engine = engine
            app.state.segmenter = Segmenter()
            with Session(engine) as db:
                import_benchmark(db)
            yield
        finally:
            engine.dispose()

    app = FastAPI(
        title="Solar Lab · Корональные дыры",
        version="0.4.0",
        description=(
            "Сегментация SDO/AIA и анализ экспериментов CHASM-SWPC. "
            "Для запуска эксперимента и удаления истории нажмите Authorize, "
            "введите ADMIN_USER и ADMIN_PASSWORD из .env. Остальные маршруты открыты."
        ),
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def start_timer(request: Request, call_next: RequestResponseEndpoint) -> Response:
        request.state.started = perf_counter()
        return await call_next(request)

    for router in (general.router, experiments.router, predictions.router):
        app.include_router(router)
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/", include_in_schema=False)
    def home() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    return app


app = create_app()
