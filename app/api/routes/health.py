from fastapi import APIRouter

from app.core.device_manager import DeviceManager
from app.core.schemas import DeviceStatus, HealthResponse
from app.providers.state import provider

router = APIRouter(tags=["health"])
device_manager = DeviceManager()


@router.get("/health", response_model=HealthResponse)
def health_check():
    available = set(device_manager.available_devices())

    devices = {
        "NPU": DeviceStatus(name="NPU", available="NPU" in available),
        "GPU": DeviceStatus(name="GPU", available="GPU" in available),
        "CPU": DeviceStatus(name="CPU", available="CPU" in available),
    }

    return HealthResponse(
        status="healthy",
        devices=devices,
        loaded_models=len(provider.loaded),
    )