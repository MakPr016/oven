from fastapi import APIRouter

from app.core.schemas import ModelInfo, ModelListResponse
from app.providers.state import provider
from app.services.model_registry import ModelRegistry

router = APIRouter(prefix="/v1/models", tags=["models"])
registry = ModelRegistry()


@router.get("", response_model=ModelListResponse)
def list_models():
    items = []

    for model in registry.list_models():
        loaded = provider.loaded.get(model["id"])
        items.append(
            ModelInfo(
                id=model["id"],
                loaded=loaded is not None,
                device=loaded["device"] if loaded else None,
                path=model["path"],
            )
        )

    return ModelListResponse(data=items)