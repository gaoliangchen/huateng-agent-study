"""Google Gemini 适配器：generateContent 协议，角色、工具与参数命名均与 OpenAI 不同。"""

from __future__ import annotations

import json
from collections.abc import Iterable
from typing import Any

from app.adapters.base import (
    BaseAdapter,
    ChatRequest,
    ChatResponse,
    StreamChunk,
    map_finish_reason,
    parse_usage,
)

FINISH_REASONS = {
    "STOP": "stop",
    "MAX_TOKENS": "length",
    "SAFETY": "content_filter",
    "RECITATION": "content_filter",
    "OTHER": "stop",
}


def to_gemini_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """把 JSON Schema 转成 Gemini 的 responseSchema。

    Gemini 只接受 OpenAPI 子集：类型要大写，联合类型里的 null 折叠为 nullable，
    并不支持 additionalProperties 等字段，这里只保留它认识的键。
    """

    result: dict[str, Any] = {}
    type_value = schema.get("type")
    if isinstance(type_value, list):
        types = [item for item in type_value if item != "null"]
        type_value = types[0] if types else None
        if "null" in schema["type"]:
            result["nullable"] = True
    if type_value:
        result["type"] = str(type_value).upper()
    if "description" in schema:
        result["description"] = schema["description"]
    if "enum" in schema:
        result["enum"] = list(schema["enum"])
    if "required" in schema:
        result["required"] = list(schema["required"])
    if "properties" in schema:
        result["properties"] = {key: to_gemini_schema(value) for key, value in schema["properties"].items()}
    if "items" in schema:
        result["items"] = to_gemini_schema(schema["items"])
    return result


class GeminiAdapter(BaseAdapter):
    """Gemini 的模型名在 URL 路径里，鉴权用 x-goog-api-key 请求头。"""

    name = "gemini"
    default_base_url = "https://generativelanguage.googleapis.com/v1beta"

    def url(self, request: ChatRequest, stream: bool) -> str:
        action = "streamGenerateContent?alt=sse" if stream else "generateContent"
        return f"{self.base_url}/models/{request.model}:{action}"

    def headers(self) -> dict[str, str]:
        return {"x-goog-api-key": self.api_key}

    def payload(self, request: ChatRequest) -> dict[str, Any]:
        contents: list[dict[str, Any]] = []
        system: list[str] = []
        for message in request.messages:
            role = message["role"]
            if role == "system":
                system.append(message["content"])
                continue
            if role == "tool":
                # 工具结果在 Gemini 里是 user 消息中的 functionResponse 部分。
                contents.append(
                    {
                        "role": "user",
                        "parts": [
                            {
                                "functionResponse": {
                                    "name": message.get("name") or "tool",
                                    "response": {"result": message["content"]},
                                }
                            }
                        ],
                    }
                )
                continue
            parts: list[dict[str, Any]] = []
            if message.get("content"):
                parts.append({"text": message["content"]})
            if role == "assistant":
                for call in message.get("tool_calls") or ():
                    parts.append(
                        {
                            "functionCall": {
                                "name": call["function"]["name"],
                                "args": json.loads(call["function"].get("arguments") or "{}"),
                            }
                        }
                    )
            contents.append({"role": "model" if role == "assistant" else "user", "parts": parts})

        body: dict[str, Any] = {"contents": contents}
        if system:
            body["systemInstruction"] = {"parts": [{"text": "\n".join(system)}]}
        generation: dict[str, Any] = {}
        if request.temperature is not None:
            generation["temperature"] = request.temperature
        if request.max_tokens is not None:
            generation["maxOutputTokens"] = request.max_tokens
        if request.response_schema is not None:
            # Gemini 用 responseMimeType + responseSchema 约束结构化输出。
            generation["responseMimeType"] = "application/json"
            generation["responseSchema"] = to_gemini_schema(request.response_schema)
        if generation:
            body["generationConfig"] = generation
        if request.tools:
            # Gemini 只接受 name/description/parameters，需要去掉 OpenAI 的 type 外壳。
            body["tools"] = [
                {
                    "functionDeclarations": [
                        {
                            "name": tool["function"]["name"],
                            "description": tool["function"].get("description", ""),
                            "parameters": tool["function"].get("parameters") or {"type": "object"},
                        }
                        for tool in request.tools
                    ]
                }
            ]
        return body

    @staticmethod
    def _parts(data: dict[str, Any]) -> list[dict[str, Any]]:
        candidates = data.get("candidates") or ()
        if not candidates:
            return []
        return (candidates[0].get("content") or {}).get("parts") or []

    @staticmethod
    def _tool_call(part: dict[str, Any], index: int) -> dict[str, Any]:
        call = part["functionCall"]
        return {
            "index": index,
            "id": f"call_{index}",
            "type": "function",
            "function": {"name": call.get("name"), "arguments": json.dumps(call.get("args") or {}, ensure_ascii=False)},
        }

    @staticmethod
    def _usage(data: dict[str, Any]):
        return parse_usage(data.get("usageMetadata"), "promptTokenCount", "candidatesTokenCount")

    def parse_response(self, data: dict[str, Any], request: ChatRequest) -> ChatResponse:
        text: list[str] = []
        calls: list[dict[str, Any]] = []
        for part in self._parts(data):
            if "text" in part:
                text.append(part["text"])
            elif "functionCall" in part:
                calls.append(self._tool_call(part, len(calls)))
        candidate = (data.get("candidates") or [{}])[0]
        return ChatResponse(
            content="".join(text) or None,
            tool_calls=tuple(calls),
            finish_reason=map_finish_reason(candidate.get("finishReason"), FINISH_REASONS),
            usage=self._usage(data),
        )

    def parse_stream_chunk(self, event: str, data: dict[str, Any], state: dict[str, Any]) -> Iterable[StreamChunk]:
        for part in self._parts(data):
            if part.get("text"):
                yield StreamChunk(kind="content", data=part["text"])
            elif "functionCall" in part:
                # Gemini 的流式工具调用一次性给出完整参数，直接用自增序号造 id。
                index = state.get("tool_index", 0)
                state["tool_index"] = index + 1
                yield StreamChunk(kind="tool_call", data=self._tool_call(part, index))
        candidate = (data.get("candidates") or [{}])[0]
        if candidate.get("finishReason"):
            yield StreamChunk(kind="finish", data=map_finish_reason(candidate["finishReason"], FINISH_REASONS))
        usage = self._usage(data)
        if usage:
            yield StreamChunk(kind="usage", data=usage)
