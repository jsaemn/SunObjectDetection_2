from datetime import UTC, date, datetime

from sqlalchemy import JSON, DateTime, String, create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class Run(Base):
    __tablename__ = "experiments"
    id: Mapped[int] = mapped_column(primary_key=True)
    source_id: Mapped[str | None] = mapped_column(String(80), unique=True)
    method: Mapped[str] = mapped_column(String(64), index=True)
    dataset: Mapped[str] = mapped_column(String(80))
    kind: Mapped[str] = mapped_column(String(16))
    status: Mapped[str] = mapped_column(String(16), default="completed")
    parameters: Mapped[dict[str, int | float | str | None]] = mapped_column(JSON)
    metrics: Mapped[list[dict[str, int | float | str | None]]] = mapped_column(JSON)
    epochs: Mapped[list[dict[str, int | float]]] = mapped_column(JSON)


class Inference(Base):
    __tablename__ = "predictions"
    id: Mapped[int] = mapped_column(primary_key=True)
    timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC)
    )
    day: Mapped[date | None]
    model: Mapped[str] = mapped_column(String(16), index=True)
    threshold: Mapped[float]
    elapsed_ms: Mapped[float]
    response_ms: Mapped[float | None]
    area_pct: Mapped[float]
    iou: Mapped[float | None]


def connect(url: str) -> Engine:
    return create_engine(url, pool_pre_ping=True)
