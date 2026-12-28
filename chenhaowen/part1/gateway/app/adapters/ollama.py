"""Ollama 本地模型适配器：走原生 /api/chat 协议，流式响应是 NDJSON 而非 SSE。"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Iterable
from typing import Any

import httpx

from app.adapters.base import (
    AdapterError,
    BaseAdapter,
    ChatRequest,
    ChatResponse,
    StreamChunk,
    Usage,
    map_finish_reason,
)

FINISH_REASONS = {"stop": "stop", "length": "length"}


def _tool_calls(raw_calls: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Ollama 返回对象形式的 arguments 且没有 id，这里补成 OpenAI 风格。"""

    calls = []
    for index, call in enumerate(raw_calls):
        function = call.get("function") or {}
        arguments = function.get("arguments")
        calls.append(
            {
                "index": index,
                "id": call.get("id") or f"call_{index}",
                "type": "function",
                "function": {
                    "name": function.get("name"),
                    "arguments": arguments if isinstance(arguments, str) else json.dumps(arguments or {}, ensure_ascii=False),
                },
            }
        )
    return calls


def _usage(data: dict[str, Any]) -> Usage | None:
    prompt, completion = data.get("prompt_eval_count"), data.get("eval_count")
    if isinstance(prompt, int) and isinstance(completion, int):
        return Usage(prompt_tokens=prompt, completion_tokens=completion)
    return None


class OllamaAdapter(BaseAdapter):
    """本地服务默认不鉴权；temperature、max_tokens 分别对应 options 里的两个字段。"""

    name = "ollama"
    path = "/api/chat"
    default_base_url = "http://localhost:11434"

    def payload(self, request: ChatRequest) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": request.model,
            "messages": list(request.messages),
            "stream": request.stream,
        }
        options: dict[str, Any] = {}
        if request.temperature is not None:
            options["temperature"] = request.temperature
        if request.max_tokens is not None:
            options["num_predict"] = request.max_tokens
        if options:
            body["options"] = options
        if request.response_schema is not None:
            # Ollama 0.5+ 的 format 参数直接接受 JSON Schema。
            body["format"] = request.response_schema
        if request.tools:
            body["tools"] = list(request.tools)
        return body

    def parse_response(self, data: dict[str, Any], request: ChatRequest) -> ChatResponse:
        message = data.get("message") or {}
        calls = _tool_calls(message.get("tool_calls") or ())
        return ChatResponse(
            content=message.get("content") or None,
            tool_calls=tuple(calls),
            finish_reason="tool_calls" if calls else map_finish_reason(data.get("done_reason"), FINISH_REASONS),
            usage=_usage(data),
        )

    async def iter_stream(self, response: httpx.Response, request: ChatRequest) -> AsyncIterator[StreamChunk]:
        async for line in response.aiter_lines():
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError as exc:
                raise AdapterError(502, "upstream_error", "上游 NDJSON 格式异常") from exc
            if data.get("error"):
                raise AdapterError(502, "upstream_error", "上游流式响应失败")
            message = data.get("message") or {}
            if message.get("content"):
                yield StreamChunk(kind="content", data=message["content"])
            for call in _tool_calls(message.get("tool_calls") or ()):
                yield StreamChunk(kind="tool_call", data=call)
            if data.get("done"):
                yield StreamChunk(kind="finish", data=map_finish_reason(data.get("done_reason"), FINISH_REASONS))
                usage = _usage(data)
                if usage:
                    yield StreamChunk(kind="usage", data=usage)
