from typing import Literal, Optional

from pydantic import BaseModel, Field

DeviceLiteral = Literal["NPU", "GPU", "CPU", "AUTO"]
RoleLiteral = Literal["system", "user", "assistant"]


class ChatMessage(BaseModel):
    role: RoleLiteral
    content: str


class ChatCompletionRequest(BaseModel):
    model: str
    messages: list[ChatMessage]
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float = Field(default=0.9, ge=0.0, le=1.0)
    max_tokens: int = Field(default=256, ge=1, le=4096)
    stream: bool = False
    device: DeviceLiteral = "AUTO"


class ChatChoiceMessage(BaseModel):
    role: str = "assistant"
    content: str


class ChatChoice(BaseModel):
    index: int = 0
    message: ChatChoiceMessage
    finish_reason: str = "stop"


class Usage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class ChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    device: str
    choices: list[ChatChoice]
    usage: Usage


class DeviceStatus(BaseModel):
    name: str
    available: bool


class HealthResponse(BaseModel):
    status: str
    devices: dict[str, DeviceStatus]
    loaded_models: int


class ModelInfo(BaseModel):
    id: str
    object: str = "model"
    owned_by: str = "local"
    loaded: bool = False
    device: Optional[str] = None
    path: str


class ModelListResponse(BaseModel):
    object: str = "list"
    data: list[ModelInfo]