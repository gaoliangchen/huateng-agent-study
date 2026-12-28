"""Anthropic Claude 适配器：Messages 协议，消息与工具格式和 OpenAI 不同。"""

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
    parse_usage,
)

FINISH_REASONS = {"end_turn": "stop", "tool_use": "tool_calls", "max_tokens": "length", "stop_sequence": "stop"}

# 结构化输出用的工具名，只在 response_schema 存在时使用。
STRUCTURED_TOOL = "structured_output"


class AnthropicAdapter(BaseAdapter):
    """Claude 使用 x-api-key 与 anthropic-version 请求头，system 是顶层字段。"""

    name = "anthropic"
    path = "/messages"
    default_base_url = "https://api.anthropic.com/v1"
    default_max_tokens = 4096

    def headers(self) -> dict[str, str]:
        return {"x-api-key": self.api_key, "anthropic-version": "2023-06-01"}

    def payload(self, request: ChatRequest) -> dict[str, Any]:
        messages: list[dict[str, Any]] = []
        system: list[str] = []
        for message in request.messages:
            role = message["role"]
            if role == "system":
                system.append(message["content"])
            elif role == "tool":
                # 工具结果在 Anthropic 里是 user 消息中的 tool_result 内容块。
                messages.append(
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": message["tool_call_id"],
                                "content": message["content"],
                            }
                        ],
                    }
                )
            elif role == "assistant" and message.get("tool_calls"):
                # assistant 的工具调用要拆成 tool_use 内容块，arguments 需还原成对象。
                blocks: list[dict[str, Any]] = []
                if message.get("content"):
                    blocks.append({"type": "text", "text": message["content"]})
                for call in message["tool_calls"]:
                    try:
                        arguments = json.loads(call["function"]["arguments"] or "{}")
                    except (KeyError, TypeError, ValueError) as exc:
                        raise AdapterError(400, "invalid_request", "工具参数不是合法 JSON") from exc
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": call["id"],
                            "name": call["function"]["name"],
                            "input": arguments,
                        }
                    )
                messages.append({"role": "assistant", "content": blocks})
            else:
                messages.append({"role": role, "content": message["content"]})

        body: dict[str, Any] = {
            "model": request.model,
            "messages": messages,
            # Anthropic 强制要求 max_tokens。
            "max_tokens": request.max_tokens or self.default_max_tokens,
            "stream": request.stream,
        }
        if system:
            body["system"] = "\n".join(system)
        if request.response_schema is not None:
            # Anthropic 没有 response_format，用"强制调用某个工具"等价实现结构化输出。
            body["tools"] = [
                {
                    "name": STRUCTURED_TOOL,
                    "description": "按约定结构返回最终结果",
                    "input_schema": request.response_schema,
                }
            ]
            body["tool_choice"] = {"type": "tool", "name": STRUCTURED_TOOL}
        else:
            if request.tools and request.tool_choice != "none":
                # OpenAI 的 function.parameters 在 Anthropic 中叫 input_schema。
                body["tools"] = [
                    {
                        "name": tool["function"]["name"],
                        "description": tool["function"].get("description", ""),
                        "input_schema": tool["function"].get("parameters") or {"type": "object"},
                    }
                    for tool in request.tools
                ]
            if request.tool_choice == "required":
                body["tool_choice"] = {"type": "any"}
            elif request.tool_choice == "auto":
                body["tool_choice"] = {"type": "auto"}
        if request.temperature is not None:
            if not 0 <= request.temperature <= 1:
                raise AdapterError(400, "capability_not_supported", "Claude 的 temperature 必须在 0 到 1 之间")
            body["temperature"] = request.temperature
        return body

    def parse_response(self, data: dict[str, Any], request: ChatRequest) -> ChatResponse:
        text: list[str] = []
        calls: list[dict[str, Any]] = []
        structured: str | None = None
        for block in data["content"]:
            if block["type"] == "text":
                text.append(block["text"])
            elif block["type"] == "tool_use" and request.response_schema is not None:
                # 结构化输出：把强制工具的入参还原成 JSON 正文，不作为工具调用暴露。
                structured = json.dumps(block["input"], ensure_ascii=False)
            elif block["type"] == "tool_use":
                # 反向转换：对象重新编码成 OpenAI 风格的 arguments 字符串。
                calls.append(
                    {
                        "id": block["id"],
                        "type": "function",
                        "function": {
                            "name": block["name"],
                            "arguments": json.dumps(block["input"], ensure_ascii=False),
                        },
                    }
                )
        return ChatResponse(
            content=structured if structured is not None else "".join(text) or None,
            tool_calls=tuple(calls),
            finish_reason="stop" if structured is not None else map_finish_reason(data.get("stop_reason"), FINISH_REASONS),
            usage=parse_usage(data.get("usage"), "input_tokens", "output_tokens"),
        )

    async def iter_stream(self, response: httpx.Response, request: ChatRequest) -> AsyncIterator[StreamChunk]:
        """结构化模式下把流式工具参数攒成完整 JSON，一次性作为正文下发。"""

        if request.response_schema is None:
            async for chunk in super().iter_stream(response, request):
                yield chunk
            return

        arguments: list[str] = []
        finish = "stop"
        usage: Usage | None = None
        async for chunk in super().iter_stream(response, request):
            if chunk.kind == "tool_call":
                arguments.append((chunk.data.get("function") or {}).get("arguments", ""))
            elif chunk.kind == "finish":
                # 强制工具调用的结束原因是 tool_use，对客户端仍表现为正常结束。
                finish = "stop" if chunk.data == "tool_calls" else chunk.data
            elif chunk.kind == "usage":
                usage = chunk.data
        yield StreamChunk(kind="content", data="".join(arguments))
        yield StreamChunk(kind="finish", data=finish)
        if usage is not None:
            yield StreamChunk(kind="usage", data=usage)

    def new_stream_state(self) -> dict[str, Any]:
        return {"prompt_tokens": None, "completion_tokens": None}

    def parse_stream_chunk(self, event: str, data: dict[str, Any], state: dict[str, Any]) -> Iterable[StreamChunk]:
        if event == "message_start":
            state["prompt_tokens"] = (data.get("message", {}).get("usage") or {}).get("input_tokens")
        elif event == "content_block_start":
            block = data.get("content_block") or {}
            if block.get("type") == "tool_use":
                # 先产出工具名和空参数，后续参数通过 input_json_delta 补齐。
                yield StreamChunk(
                    kind="tool_call",
                    data={
                        "index": data.get("index", 0),
                        "id": block.get("id"),
                        "type": "function",
                        "function": {"name": block.get("name"), "arguments": ""},
                    },
                )
        elif event == "content_block_delta":
            delta = data.get("delta") or {}
            if delta.get("type") == "text_delta":
                yield StreamChunk(kind="content", data=delta["text"])
            elif delta.get("type") == "thinking_delta":
                yield StreamChunk(kind="reasoning", data=delta.get("thinking", ""))
            elif delta.get("type") == "input_json_delta":
                yield StreamChunk(
                    kind="tool_call",
                    data={"index": data.get("index", 0), "function": {"arguments": delta.get("partial_json", "")}},
                )
        elif event == "message_delta":
            reason = (data.get("delta") or {}).get("stop_reason")
            if reason:
                yield StreamChunk(kind="finish", data=map_finish_reason(reason, FINISH_REASONS))
            state["completion_tokens"] = (data.get("usage") or {}).get("output_tokens")
            prompt, completion = state["prompt_tokens"], state["completion_tokens"]
            # 两侧都拿到才上报用量，避免给出不完整的数字。
            if isinstance(prompt, int) and isinstance(completion, int):
                yield StreamChunk(
                    kind="usage",
                    data=Usage(prompt_tokens=prompt, completion_tokens=completion),
                )
