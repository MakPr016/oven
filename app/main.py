from fastapi import FastAPI

from app.api.routes.chat import router as chat_router
from app.api.routes.health import router as health_router
from app.api.routes.models import router as models_router
from app.core.config import settings

app = FastAPI(
    title=settings.app_name,
    version="0.1.0",
    description="Gemma + OpenVINO local MVP with CPU/GPU/NPU switching",
)

app.include_router(health_router)
app.include_router(models_router)
app.include_router(chat_router)