import io
import secrets
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import jwt
import numpy as np
import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.config import ROOT, Settings
from app.main import create_app


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    settings = Settings(
        database_url=f"sqlite:///{tmp_path}/solar.db",
        admin_user="tester",
        admin_password=SecretStr(secrets.token_hex(18)),
        jwt_secret=SecretStr(secrets.token_hex(32)),
    )
    cfg = Config(str(ROOT / "alembic.ini"))
    cfg.attributes["database_url"] = settings.database_url
    command.upgrade(cfg, "head")
    return settings


@pytest.fixture
def client(settings: Settings) -> Iterator[TestClient]:
    with TestClient(create_app(settings)) as client:
        yield client


@pytest.fixture
def auth(client: TestClient, settings: Settings) -> dict[str, str]:
    response = client.post(
        "/token",
        data={
            "username": settings.admin_user,
            "password": settings.admin_password.get_secret_value(),
        },
    )
    assert response.status_code == 200
    return {"Authorization": "Bearer " + response.json()["access_token"]}


def test_info(client: TestClient) -> None:
    assert client.get("/health").json() == {"status": "ok", "models": 4}
    response = client.get("/info")
    assert response.status_code == 200
    assert len(response.json()["observations"]) == 58
    assert len(client.get("/models").json()) == 4
    assert client.get("/docs").status_code == 200
    paths = client.get("/openapi.json").json()["paths"]
    assert paths["/experiments"]["post"]["security"]
    assert paths["/history"]["delete"]["security"]
    assert "multipart/form-data" in paths["/forward"]["post"]["requestBody"]["content"]


def test_restarts(settings: Settings) -> None:
    for _ in range(2):
        with TestClient(create_app(settings)) as client:
            assert len(client.get("/experiments").json()) == 13
            assert len(client.get("/experiments?method=U-Net&limit=2&offset=2").json()) == 1
            assert client.get("/experiments/500/metrics").status_code == 404


def test_ranking(client: TestClient) -> None:
    data = client.get("/models/compare").json()
    assert len(data["rows"]) == 7
    assert data["rows"][0]["method"] == "SolarNet Scale ×3"
    assert data["rows"][0]["mean"] == pytest.approx(0.44739855)
    best = next(row for row in data["rows"] if row["method"] == "U-Net")
    assert best["method"] == "U-Net" and best["runs"] == 3
    assert best["mean"] == pytest.approx(0.413730651)
    assert best["std"] == pytest.approx(0.006442, abs=1e-5)
    assert (
        client.get("/models/compare?metric=coverage_mae_pp").json()["rows"][0]["method"]
        == "SolarNet Compact"
    )
    assert client.get("/models/compare?split=val").json()["rows"][0]["days"] == 55


def test_errors(client: TestClient) -> None:
    assert client.post("/forward").status_code == 400
    assert (
        client.post("/forward", data={"day": "2024-12-07", "threshold": "nan"}).status_code == 422
    )
    assert client.post("/forward", data={"day": "2024-01-02"}).status_code == 404
    assert client.get("/history?offset=-1").status_code == 422
    assert client.get("/experiments?limit=101").status_code == 422
    assert client.get("/models/compare?metric=bad").status_code == 422
    assert client.post("/forward", files={"file": ("a.npy", b"bad")}).status_code == 400
    assert client.post("/forward", files={"file": ("a.npy", b"a" * 140000)}).status_code == 413
    for value in (0, np.nan, np.inf):
        stream = io.BytesIO()
        np.save(stream, np.full((2, 128, 128), value, dtype=np.float32))
        assert (
            client.post("/forward", files={"file": ("a.npy", stream.getvalue())}).status_code == 400
        )
    assert client.get("/stats").json()["calls"] == 0


def test_auth(client: TestClient, settings: Settings) -> None:
    trial = {"model": "unet", "threshold": 0.5}
    assert client.post("/experiments", json=trial).status_code == 401
    assert client.delete("/history").status_code == 401
    assert client.delete("/history", headers={"Authorization": "Bearer bad"}).status_code == 401
    assert client.post("/token", data={"username": "tester", "password": "bad"}).status_code == 401
    now = datetime.now(UTC)
    for minutes, code in ((-1, 401), (1, 403)):
        token = jwt.encode(
            {
                "iss": "solar",
                "sub": "tester",
                "role": "reader",
                "iat": now,
                "exp": now + timedelta(minutes=minutes),
            },
            settings.jwt_secret.get_secret_value(),
            algorithm="HS256",
        )
        assert (
            client.delete("/history", headers={"Authorization": "Bearer " + token}).status_code
            == code
        )


@pytest.mark.parametrize(("model", "expected"), [("unet", 0.43861322), ("dilated", 0.45428391)])
def test_validation(client: TestClient, auth: dict[str, str], model: str, expected: float) -> None:
    comparison = client.get("/models/compare?split=val").json()
    assert (
        client.post("/experiments", headers=auth, json={"model": model, "threshold": 0}).status_code
        == 422
    )
    response = client.post(
        "/experiments",
        headers=auth,
        json={"model": model, "threshold": 0.85 if model == "unet" else 0.75},
    )
    assert response.status_code == 201
    result = response.json()
    assert result["metrics"][0]["days"] == 55
    assert result["metrics"][0]["mean_iou"] == pytest.approx(expected, abs=0.0001)
    assert client.get(f"/experiments/{result['id']}/metrics").json() == result
    assert client.get("/models/compare?split=val").json() == comparison


def test_forward(client: TestClient, auth: dict[str, str]) -> None:
    day = "2024-12-07"
    result = client.post("/forward", data={"day": day}).json()
    assert result["iou"] == pytest.approx(539 / 817)
    assert result["pixels"] == 552 and result["regions"] == 4
    assert np.asarray(result["mask"]).shape == (128, 128)
    example = client.get(f"/observations/{day}").content
    other = client.post("/forward", files={"file": ("a.npy", example)}).json()
    assert other["mask"] == result["mask"] and other["iou"] is None
    assert client.get("/history?model=unet&limit=1").json()[0]["day"] is None
    times = client.get("/stats").json()
    assert times["calls"] == 2 and times["p95_ms"] >= times["p50_ms"] > 0
    assert client.delete("/history", headers=auth).json() == {"deleted": 2}
    assert client.get("/history").json() == []
    assert len(client.get("/experiments").json()) == 13


def test_migration_roundtrip(settings: Settings) -> None:
    cfg = Config(str(ROOT / "alembic.ini"))
    cfg.attributes["database_url"] = settings.database_url
    command.downgrade(cfg, "base")
    command.upgrade(cfg, "head")
    command.check(cfg)


def test_archive_matches_checkpoint() -> None:
    """Compare CPU masks with the per-day CUDA confusion counts at the original thresholds."""
    import csv

    from app.services.inference import Segmenter, channels

    with (ROOT / "results/checkpoint3/per_day.csv").open() as stream:
        benchmark = {
            (row["method"], row["date"]): row
            for row in csv.DictReader(stream)
            if row["split"] == "test" and row["seed"] == "13"
        }
    with (ROOT / "results/solar/per_day.csv").open() as stream:
        benchmark.update(
            {
                (row["method"], row["date"]): row
                for row in csv.DictReader(stream)
                if row["split"] == "test"
                and row["method"].startswith("SolarNet")
                and row["seed"] in ("13", "")
            }
        )
    models = Segmenter()
    for network, threshold in models.defaults.items():
        differences = 0
        for day, index in models.test.items():
            label = models.target[index]
            planes = channels(models.images[index], models.disk)
            mask = models.mask(network, planes, threshold)
            row = benchmark[network.label, str(day)]
            differences += abs(int((mask & label).sum()) - int(row["tp"]))
            differences += abs(int((mask & ~label).sum()) - int(row["fp"]))
        # Values close to the cutoff can round differently on CPU and CUDA.
        assert differences <= 2


@pytest.mark.parametrize(
    ("name", "threshold", "seeds"), [("compact", 0.67, [13]), ("scale", 0.33, [13, 37, 73])]
)
def test_solar(client: TestClient, name: str, threshold: float, seeds: list[int]) -> None:
    models = {d["id"]: d for d in client.get("/info").json()["models"]}
    assert models[name]["seeds"] == seeds
    assert models[name]["seed"] == (13 if len(seeds) == 1 else None)
    day = "2024-12-07"
    result = client.post("/forward", data={"day": day, "model": name}).json()
    assert result["threshold"] == threshold
    assert len(models[name]["daily_iou"]) == 58
    assert models[name]["daily_iou"][day] == pytest.approx(result["iou"])
    content = client.get(f"/observations/{day}").content
    other = client.post("/forward", data={"model": name}, files={"file": ("a.npy", content)}).json()
    assert other["mask"] == result["mask"] and other["reference"] is None
