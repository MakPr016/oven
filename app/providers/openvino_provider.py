from __future__ import annotations

from pathlib import Path
from typing import Any

try:
    import openvino_genai as ov_genai
except Exception:
    ov_genai = None


class OpenVINOProvider:
    def __init__(self) -> None:
        self.loaded: dict[str, Any] = {}

    def load_model(self, model_id: str, model_path: Path, device: str):
        if ov_genai is None:
            raise RuntimeError("openvino_genai is not installed correctly")

        if not model_path.exists():
            raise FileNotFoundError(f"Model path does not exist: {model_path}")

        pipeline = ov_genai.LLMPipeline(str(model_path), device)
        self.loaded[model_id] = {
            "pipeline": pipeline,
            "device": device,
            "path": str(model_path),
        }
        return self.loaded[model_id]

    def is_loaded(self, model_id: str) -> bool:
        return model_id in self.loaded

    def unload_model(self, model_id: str) -> None:
        self.loaded.pop(model_id, None)

    def generate(
        self,
        model_id: str,
        prompt: str,
        max_tokens: int = 256,
        temperature: float = 0.7,
    ):
        item = self.loaded[model_id]
        pipeline = item["pipeline"]

        result = pipeline.generate(
            prompt,
            max_new_tokens=max_tokens,
            temperature=temperature,
        )

        return str(result), item["device"]