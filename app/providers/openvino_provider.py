from __future__ import annotations

from pathlib import Path
from typing import Any

from optimum.intel.openvino import OVModelForVisualCausalLM
from transformers import AutoProcessor


class OpenVINOProvider:
    def __init__(self) -> None:
        self.loaded: dict[str, Any] = {}

    def load_model(self, model_id: str, model_path: Path, device: str):
        if not model_path.exists():
            raise FileNotFoundError(f"Model path does not exist: {model_path}")

        processor = AutoProcessor.from_pretrained(
            str(model_path),
            trust_remote_code=True,
        )
        model = OVModelForVisualCausalLM.from_pretrained(
            str(model_path),
            device=device,
            trust_remote_code=True,
        )

        self.loaded[model_id] = {
            "model": model,
            "processor": processor,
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
        messages: list[dict],
        max_tokens: int = 256,
        temperature: float = 0.7,
    ) -> tuple[str, str]:
        item = self.loaded[model_id]
        model = item["model"]
        processor = item["processor"]

        chat_messages = []
        for m in messages:
            chat_messages.append(
                {
                    "role": m["role"],
                    "content": [
                        {
                            "type": "text",
                            "text": m["content"],
                        }
                    ],
                }
            )

        prompt = processor.apply_chat_template(
            chat_messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        inputs = processor(
            text=prompt,
            return_tensors="pt",
        )

        input_len = inputs["input_ids"].shape[-1]

        outputs = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            do_sample=temperature > 0,
            temperature=temperature,
        )

        response = processor.decode(
            outputs[0][input_len:],
            skip_special_tokens=True,
        )

        return response, item["device"]