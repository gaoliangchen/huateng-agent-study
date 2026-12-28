"""对外 HTTP 接口：OpenAI 兼容的 Chat Completions，默认以 SSE 流式返回。"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter
from fastapi.responses import JSONResponse, StreamingResponse

from app.schemas import ChatCompletionRequest
from app.service.gateway import get_gateway

router = APIRouter()

# 关闭中间层缓冲，否则流式内容会被攒齐后一次性下发。
SSE_HEADERS = {
    "Cache-Control": "no-cache",
    "X-Accel-Buffering": "no",
}


@router.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/v1/usage")
async def usage() -> dict[str, Any]:
    """各模型进程内累计的 Token 用量，进程重启后清零。"""

    return get_gateway().usage()


@router.post("/v1/chat/completions")
async def chat_completions(payload: ChatCompletionRequest):
    """stream=true（默认）返回 text/event-stream，stream=false 返回完整 JSON。"""

    gateway = get_gateway()
    request = payload.to_chat_request()
    if payload.stream:
        # 先解析一次：模型未登记等配置错误要返回 404，而不是 200 的空流。
        gateway.resolve(payload.model)
        return StreamingResponse(
            gateway.sse_stream(request),
            media_type="text/event-stream",
            headers=SSE_HEADERS,
        )
    result = await gateway.complete(request)
    return JSONResponse(gateway.completion_payload(payload.model, result))
