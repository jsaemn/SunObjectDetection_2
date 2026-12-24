from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "app" / "artifacts"
STATIC = ROOT / "app" / "static"
SOURCE = ROOT / "results" / "checkpoint3"
SOLAR = ROOT / "results" / "solar"
DATASET = "CHASM-SWPC 2024 / 128 px / v1"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore")
    database_url: str = "sqlite:///./solar.sqlite"
    jwt_secret: SecretStr = Field(min_length=32)
    admin_user: str = Field(default="researcher", min_length=1, max_length=64)
    admin_password: SecretStr = Field(min_length=12)
    token_minutes: int = Field(default=30, ge=1, le=1440)
