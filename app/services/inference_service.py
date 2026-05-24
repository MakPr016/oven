from time import time

from app.core.config import settings
from app.core.device_manager import DeviceManager
from app.core.schemas import (
    ChatChoice,
    ChatChoiceMessage,
    ChatCompletionResponse,
    Usage,
)
from app.providers.state import provider
from app.services.model_registry import ModelRegistry

device_manager = DeviceManager()
registry = ModelRegistry()


class InferenceService:
    def ensure_model_loaded(self, model_id: str, requested_device: str) -> str:
        device = device_manager.resolve_device(requested_device or settings.default_device)

        if not provider.is_loaded(model_id):
            model_path = registry.resolve_model_path(model_id)
            provider.load_model(model_id, model_path, device)

        return device

    def chat(
        self,
        model_id: str,
        messages: list[dict],
        requested_device: str,
        max_tokens: int,
        temperature: float,
    ) -> ChatCompletionResponse:
        self.ensure_model_loaded(model_id, requested_device)

        prompt = "\n".join(f"{m['role']}: {m['content']}" for m in messages)
        text, actual_device = provider.generate(
            model_id,
            prompt,
            max_tokens=max_tokens,
            temperature=temperature,
        )

        now = int(time())
        prompt_tokens = len(prompt.split())
        completion_tokens = len(text.split())

        return ChatCompletionResponse(
            id=f"chatcmpl-{now}",
            created=now,
            model=model_id,
            device=actual_device,
            choices=[
                ChatChoice(
                    message=ChatChoiceMessage(content=text)
                )
            ],
            usage=Usage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
            ),
        )


inference_service = InferenceService()