from pathlib import Path

from app.core.config import settings


class ModelRegistry:
    def list_models(self) -> list[dict]:
        return [
            {
                "id": settings.default_model_id,
                "path": str(settings.default_model_path),
            }
        ]

    def resolve_model_path(self, model_id: str) -> Path:
        if model_id != settings.default_model_id:
            raise ValueError(f"Unknown model '{model_id}'")
        return settings.default_model_path