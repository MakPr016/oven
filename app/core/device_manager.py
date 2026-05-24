from openvino import Core


class DeviceManager:
    def __init__(self) -> None:
        self.core = Core()

    def available_devices(self) -> list[str]:
        return list(self.core.available_devices)

    def has_device(self, name: str) -> bool:
        return name.upper() in self.available_devices()

    def resolve_device(self, requested: str) -> str:
        requested = requested.upper()
        available = self.available_devices()

        if requested != "AUTO":
            if requested not in available:
                raise ValueError(f"Requested device '{requested}' is not available. Found: {available}")
            return requested

        for candidate in ["NPU", "GPU", "CPU"]:
            if candidate in available:
                return candidate

        raise ValueError("No compatible OpenVINO devices found")