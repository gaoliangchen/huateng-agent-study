"""Provider configuration and OpenAI-compatible streaming adapter."""

import json
import os
import secrets
import threading
import time
from dataclasses import dataclass
from collections.abc import AsyncIterator, Callable

import httpx


@dataclass(frozen=True)
class Provider:
    url: str
    key_name: str
    models: tuple[str, ...]


PROVIDERS = {
    "openai": Provider("https://api.openai.com/v1/chat/completions", "OPENAI_API_KEY", ("gpt-4o-mini", "gpt-4.1-mini")),
    "qwen": Provider("https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions", "DASHSCOPE_API_KEY", ("qwen3.8-flash", "qwen3.7-flash")),
    "deepseek": Provider("https://api.deepseek.com/chat/completions", "DEEPSEEK_API_KEY", ("deepseek-flash", "deepseek-v4-pro")),
}


class TaskStore:
    """Single-use in-memory requests; run only one server process."""

    def __init__(self, ttl: float = 60, clock: Callable[[], float] = time.monotonic):
        self.ttl = ttl
        self.clock = clock
        self.lock = threading.Lock()
        self.tasks: dict[str, tuple[float, tuple[str, str, str]]] = {}

    def create(self, provider: str, model: str, prompt: str) -> str:
        with self.lock:
            now = self.clock()
            self.tasks = {key: value for key, value in self.tasks.items() if value[0] > now}
            task_id = secrets.token_urlsafe(24)
            self.tasks[task_id] = (now + self.ttl, (provider, model, prompt))
            return task_id

    def consume(self, task_id: str) -> tuple[str, str, str] | None:
        with self.lock:
            item = self.tasks.pop(task_id, None)
            if item is None or item[0] <= self.clock():
                return None
            return item[1]


class UpstreamError(Exception):
    pass


async def stream_completion(provider: str, model: str, prompt: str) -> AsyncIterator[tuple[str, object]]:
    config = PROVIDERS[provider]
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    headers = {"Authorization": f"Bearer {os.environ[config.key_name]}", "Content-Type": "application/json"}
    async with httpx.AsyncClient(timeout=httpx.Timeout(60, connect=10)) as client:
        async with client.stream("POST", config.url, json=payload, headers=headers) as response:
            if response.is_error:
                await response.aread()
            response.raise_for_status()
            async for line in response.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                if not data:
                    continue
                try:
                    chunk = json.loads(data)
                except json.JSONDecodeError as exc:
                    raise UpstreamError("上游返回了无效数据") from exc
                if not isinstance(chunk, dict):
                    raise UpstreamError("上游返回了无效数据")
                if chunk.get("error"):
                    raise UpstreamError("上游服务返回错误")
                choices = chunk.get("choices") or []
                if not isinstance(choices, list):
                    raise UpstreamError("上游返回了无效数据")
                for choice in choices:
                    if not isinstance(choice, dict) or not isinstance(choice.get("delta"), dict):
                        raise UpstreamError("上游返回了无效数据")
                    content = choice["delta"].get("content")
                    if isinstance(content, str) and content:
                        yield "delta", content
                usage = chunk.get("usage")
                if usage:
                    if not isinstance(usage, dict):
                        raise UpstreamError("上游返回了无效数据")
                    normalized = {
                        "input_tokens": usage.get("prompt_tokens"),
                        "output_tokens": usage.get("completion_tokens"),
                        "total_tokens": usage.get("total_tokens"),
                    }
                    if any(value is not None for value in normalized.values()):
                        yield "usage", normalized
