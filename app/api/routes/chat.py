from fastapi import APIRouter, HTTPException

from app.core.schemas import ChatCompletionRequest, ChatCompletionResponse
from app.services.inference_service import inference_service

router = APIRouter(prefix="/v1/chat", tags=["chat"])


@router.post("/completions", response_model=ChatCompletionResponse)
def chat_completions(request: ChatCompletionRequest):
    try:
        return inference_service.chat(
            model_id=request.model,
            messages=[m.model_dump() for m in request.messages],
            requested_device=request.device,
            max_tokens=request.max_tokens,
            temperature=request.temperature,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc