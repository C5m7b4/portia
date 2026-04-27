"""Runtime settings (env-driven). Distinct from the per-model registry."""

from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="PORTIA_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    registry_path: Path = Path("models.yaml")
    host: str = "127.0.0.1"
    port: int = 11435
    log_level: str = "INFO"
    auto_dispatch_mcp: bool = True
    log_dir: Path = Path("logs")
    models_dir: Path = Path("models")
    cors_origins: list[str] = ["*"]


def get_settings() -> Settings:
    return Settings()
