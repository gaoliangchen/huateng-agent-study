"""模型客户端：直连或经由 part1 的 LLM Gateway，统一以"流式增量事件"暴露。

事件形状（供 AgentLoop 消费）：
    {"kind": "content",   "data": "文本片段"}
    {"kind": "reasoning", "data": "思维链片段"}
    {"kind": "tool_call", "data": {index,id,type,function}}
    {"kind": "usage",     "data": {prompt_tokens,...}}
    {"kind": "finish",    "data": "stop" | "tool_calls" | ...}

为什么统一走流式：
1. part1 网关的非流式响应只回填 content，会丢掉 tool_calls；
2. 前端要逐字显示，就必须一路上都是流。
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any, Literal, Protocol

import httpx

DEFAULT_GATEWAY_URL = "http://127.0.0.1:8000/v1"
DEFAULT_DIRECT_URL = "https://api.deepseek.com/v1"


class ChatBackend(Protocol):
    def stream(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> AsyncIterator[dict[str, Any]]:
        """逐条产出上面的增量事件。"""

    async def complete(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> dict[str, Any]:
        """把整轮增量聚合成一条 OpenAI 形状的响应。"""


async def _post_stream(
    url: str,
    headers: dict[str, str],
    body: dict[str, Any],
    timeout_s: float,
) -> AsyncIterator[dict[str, Any]]:
    """发一次流式请求，把 SSE 行解析成增量事件。"""
    try:
        async with httpx.AsyncClient(timeout=timeout_s) as client:
            async with client.stream("POST", url, headers=headers, json=body) as resp:
                if resp.status_code >= 400:
                    detail = (await resp.aread()).decode("utf-8", "ignore")[:300]
                    raise RuntimeError(f"模型接口返回 {resp.status_code}：{detail}")
                async for event in _iter_sse_events(resp.aiter_lines()):
                    yield event
    except httpx.HTTPError as exc:
        raise RuntimeError(f"连不上模型接口（{url}）：{type(exc).__name__}") from exc


async def _iter_sse_events(lines: AsyncIterator[str]) -> AsyncIterator[dict[str, Any]]:
    async for line in lines:
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if not data:
            continue
        if data == "[DONE]":
            return
        payload = json.loads(data)
        if payload.get("error"):
            error = payload["error"]
            raise RuntimeError(f"模型错误 {error.get('code')}：{error.get('message')}")
        if payload.get("usage"):
            yield {"kind": "usage", "data": payload["usage"]}
        for choice in payload.get("choices") or ():
            delta = choice.get("delta") or {}
            if delta.get("reasoning_content"):
                yield {"kind": "reasoning", "data": delta["reasoning_content"]}
            if delta.get("content"):
                yield {"kind": "content", "data": delta["content"]}
            for call in delta.get("tool_calls") or ():
                yield {"kind": "tool_call", "data": call}
            if choice.get("finish_reason"):
                yield {"kind": "finish", "data": choice["finish_reason"]}


def _merge_tool_call(acc: dict[int, dict[str, Any]], delta: dict[str, Any]) -> None:
    """按 index 拼接分片的 name / arguments；Ollama 一次给全量，OpenAI 会分多块。"""
    index = delta.get("index", 0)
    entry = acc.setdefault(
        index,
        {
            "index": index,
            "id": None,
            "type": "function",
            "function": {"name": "", "arguments": ""},
        },
    )
    if delta.get("id"):
        entry["id"] = delta["id"]
    function = delta.get("function") or {}
    if function.get("name"):
        entry["function"]["name"] += function["name"]
    if function.get("arguments"):
        entry["function"]["arguments"] += function["arguments"]
    if not entry["id"]:
        entry["id"] = f"call_{index}"


async def _aggregate_events(events: AsyncIterator[dict[str, Any]]) -> dict[str, Any]:
    """把增量事件聚合成 chat.completion 子集，供非流式调用方使用。"""
    text_parts: list[str] = []
    calls: dict[int, dict[str, Any]] = {}
    usage: dict[str, int] = {}
    finish_reason: str | None = None

    async for event in events:
        kind, data = event["kind"], event["data"]
        if kind == "content":
            text_parts.append(data)
        elif kind == "tool_call":
            _merge_tool_call(calls, data)
        elif kind == "usage":
            _merge_usage(usage, data)
        elif kind == "finish":
            finish_reason = data

    message: dict[str, Any] = {"role": "assistant", "content": "".join(text_parts)}
    if calls:
        message["tool_calls"] = [
            {key: value for key, value in calls[index].items() if key != "index"}
            for index in sorted(calls)
        ]
    return {
        "choices": [{"message": message, "finish_reason": finish_reason or "stop"}],
        "usage": usage,
    }


async def _aggregate_sse(lines: AsyncIterator[str]) -> tuple[dict[str, Any], dict[str, int], str | None]:
    """兼容旧用法：直接把 SSE 行聚合成 (message, usage, finish)。"""
    payload = await _aggregate_events(_iter_sse_events(lines))
    choice = payload["choices"][0]
    return choice["message"], payload["usage"], choice["finish_reason"]


def _merge_usage(acc: dict[str, int], usage: dict[str, Any]) -> None:
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        value = usage.get(key)
        if isinstance(value, int):
            acc[key] = acc.get(key, 0) + value


@dataclass(frozen=True)
class GatewayChatClient:
    """通过 part1 的 LLM Gateway 调用模型（SSE 直通）。"""

    base_url: str
    model: str
    api_key: str | None = None
    temperature: float = 0.2
    timeout_s: float = 300.0

    def _request(self, messages, tools) -> tuple[str, dict[str, str], dict[str, Any]]:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            # 网关默认就是流式；显式写上，避免默认值变化影响工具调用
            "stream": True,
            "temperature": self.temperature,
        }
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return f"{self.base_url.rstrip('/')}/chat/completions", headers, body

    def stream(self, messages, tools) -> AsyncIterator[dict[str, Any]]:
        url, headers, body = self._request(messages, tools)
        return _post_stream(url, headers, body, self.timeout_s)

    async def complete(self, messages, tools) -> dict[str, Any]:
        return await _aggregate_events(self.stream(messages, tools))


@dataclass(frozen=True)
class DirectChatClient:
    """直连任意 OpenAI Compatible 服务（DeepSeek 官方或 Ollama 的 /v1），同样走流式。"""

    base_url: str
    model: str
    api_key: str | None = None
    temperature: float = 0.2
    timeout_s: float = 300.0

    def _request(self, messages, tools) -> tuple[str, dict[str, str], dict[str, Any]]:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "temperature": self.temperature,
        }
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return f"{self.base_url.rstrip('/')}/chat/completions", headers, body

    def stream(self, messages, tools) -> AsyncIterator[dict[str, Any]]:
        url, headers, body = self._request(messages, tools)
        return _post_stream(url, headers, body, self.timeout_s)

    async def complete(self, messages, tools) -> dict[str, Any]:
        return await _aggregate_events(self.stream(messages, tools))


def build_chat_backend(
    *,
    backend: Literal["gateway", "direct"],
    base_url: str,
    api_key: str | None,
    model: str,
    temperature: float,
    timeout_s: float = 300.0,
) -> ChatBackend:
    if backend == "gateway":
        return GatewayChatClient(
            base_url=base_url,
            model=model,
            api_key=api_key,
            temperature=temperature,
            timeout_s=timeout_s,
        )
    return DirectChatClient(
        base_url=base_url,
        model=model,
        api_key=api_key,
        temperature=temperature,
        timeout_s=timeout_s,
    )
