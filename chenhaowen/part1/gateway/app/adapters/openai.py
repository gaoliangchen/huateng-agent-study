"""OpenAI 协议适配器，也是所有 OpenAI 兼容厂商的公共实现。"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from app.adapters.base import (
    BaseAdapter,
    ChatRequest,
    ChatResponse,
    StreamChunk,
    parse_usage,
)


class OpenAIAdapter(BaseAdapter):
    """OpenAI Chat Completions 协议；兼容厂商只需覆盖默认地址。"""

    name = "openai"
    path = "/chat/completions"
    default_base_url = "https://api.openai.com/v1"
    # 部分兼容厂商只支持 {"type": "json_object"}，子类可置 False。
    json_schema_supported = True
    # 是否支持 stream_options.include_usage；不支持的厂商子类置 False。
    stream_usage_supported = True

    def headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}"}

    def response_format(self, schema: dict[str, Any]) -> dict[str, Any]:
        """把统一输出结构转成厂商的 response_format 参数。"""

        if not self.json_schema_supported:
            return {"type": "json_object"}
        return {
            "type": "json_schema",
            "json_schema": {"name": "structured_output", "strict": True, "schema": schema},
        }

    def payload(self, request: ChatRequest) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": request.model,
            "messages": list(request.messages),
            "stream": request.stream,
        }
        if request.stream and self.stream_usage_supported:
            # OpenAI 流式默认不返回用量，需显式要求最后一个 chunk 带上 usage。
            body["stream_options"] = {"include_usage": True}
        if request.response_schema is not None:
            body["response_format"] = self.response_format(request.response_schema)
        if request.tools:
            body["tools"] = list(request.tools)
        if request.tool_choice:
            body["tool_choice"] = request.tool_choice
        if request.temperature is not None:
            body["temperature"] = request.temperature
        if request.max_tokens is not None:
            body["max_tokens"] = request.max_tokens
        return body

    def parse_response(self, data: dict[str, Any], request: ChatRequest) -> ChatResponse:
        choice = data["choices"][0]
        message = choice.get("message") or {}
        return ChatResponse(
            content=message.get("content"),
            tool_calls=tuple(message.get("tool_calls") or ()),
            finish_reason=choice.get("finish_reason") or "stop",
            usage=parse_usage(data.get("usage")),
        )

    def parse_stream_chunk(self, event: str, data: dict[str, Any], state: dict[str, Any]) -> Iterable[StreamChunk]:
        usage = parse_usage(data.get("usage"))
        if usage:
            yield StreamChunk(kind="usage", data=usage)
        choices = data.get("choices") or ()
        if not choices:
            # 开启 include_usage 后，最后一个 chunk 只有用量、没有候选。
            return
        choice = choices[0]
        delta = choice.get("delta") or {}
        # 思维链内容在 DeepSeek / Qwen 等模型上通过 reasoning_content 返回。
        if delta.get("reasoning_content"):
            yield StreamChunk(kind="reasoning", data=delta["reasoning_content"])
        if delta.get("content"):
            yield StreamChunk(kind="content", data=delta["content"])
        for call in delta.get("tool_calls") or ():
            # arguments 可能分多块到达，index 供网关侧聚合。
            yield StreamChunk(kind="tool_call", data=call)
        if choice.get("finish_reason"):
            yield StreamChunk(kind="finish", data=choice["finish_reason"])
        usage = parse_usage(data.get("usage"))
        if usage:
            yield StreamChunk(kind="usage", data=usage)
