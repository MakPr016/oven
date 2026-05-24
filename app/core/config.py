from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = Field(default="gemma4-openvino-mvp", alias="APP_NAME")
    app_env: str = Field(default="dev", alias="APP_ENV")
    app_host: str = Field(default="127.0.0.1", alias="APP_HOST")
    app_port: int = Field(default=8000, alias="APP_PORT")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    default_device: str = Field(default="AUTO", alias="DEFAULT_DEVICE")
    default_model_id: str = Field(
        default="OpenVINO/gemma-4-E4B-it-int4-ov",
        alias="DEFAULT_MODEL_ID",
    )
    default_model_path: Path = Field(
        default=Path("./models/gemma-4-E4B-it-int4-ov"),
        alias="DEFAULT_MODEL_PATH",
    )
    model_cache_dir: Path = Field(default=Path("./models"), alias="MODEL_CACHE_DIR")
    allow_auto_fallback: bool = Field(default=True, alias="ALLOW_AUTO_FALLBACK")


settings = Settings()