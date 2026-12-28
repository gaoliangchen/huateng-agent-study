"""网关服务：按配置选择适配器，串起 AgentLoop，并把结果序列化成 SSE 流。"""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any

from app.adapters import AdapterError, BaseAdapter, ChatRequest, StreamChunk, Usage, create_adapter
from app.config import Settings, load_settings
from app.service.agent import AgentLoop, AgentResult
from app.service.router import Router
from app.service.structured import AGENT_OUTPUT_SCHEMA, validate_agent_output
from app.service.usage import usage_meter


def sse(payload: dict[str, Any]) -> str:
    """把一条数据编码成 SSE 帧；ensure_ascii=False 让中文原样下发。"""

    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


class Gateway:
    """模型名 -> 厂商适配器 -> Agent 循环 -> 流式帧 的全链路编排。"""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.router = Router(settings)
        self._adapters: dict[str, BaseAdapter] = {}
        # 进程级累计统计；/v1/usage 与 AgentLoop 共用同一份数据。
        self.meter = usage_meter

    def adapter(self, provider: str) -> BaseAdapter:
        """适配器按需创建并复用，避免每次请求都新建连接池。"""

        adapter = self._adapters.get(provider)
        if adapter is not None:
            return adapter
        config = self.settings.providers.get(provider)
        if config is None:
            raise AdapterError(400, "unsupported_provider", f"未配置的厂商: {provider}")
        adapter = create_adapter(
            config.adapter,
            api_key=config.api_key,
            base_url=config.base_url,
            **({"api_version": config.api_version} if config.api_version else {}),
        )
        self._adapters[provider] = adapter
        return adapter

    def resolve(self, model: str) -> tuple[BaseAdapter, str]:
        """把对外模型名解析成首选适配器与上游真实模型 ID。"""

        return self.candidates(model)[0]

    def candidates(self, model: str) -> list[tuple[BaseAdapter, str]]:
        """按主模型 + 备用链返回可尝试的 (适配器, 上游模型 ID) 列表。"""

        return [(self.adapter(target.provider), target.model) for target in self.router.candidates(model)]

    def loop(self, adapter: BaseAdapter, request: ChatRequest, *, fallback_enabled: bool = True) -> AgentLoop:
        # 请求要求统一输出结构时，启用校验与修复机制。
        validator = validate_agent_output if request.response_schema == AGENT_OUTPUT_SCHEMA else None
        return AgentLoop(
            adapter,
            max_steps=self.settings.max_steps,
            call_timeout=self.settings.timeout,
            meter=self.meter,
            output_validator=validator,
            fallback_enabled=fallback_enabled,
        )

    def usage(self) -> dict[str, Any]:
        """按模型汇总进程内累计用量，供 /v1/usage 返回。"""

        snapshot = self.meter.snapshot()
        return {
            "models": {
                model: {
                    "prompt_tokens": record.prompt_tokens,
                    "completion_tokens": record.completion_tokens,
                    "total_tokens": record.total_tokens,
                    "requests": record.requests,
                }
                for model, record in snapshot.items()
            },
            "total_tokens": sum(record.total_tokens for record in snapshot.values()),
            "total_requests": sum(record.requests for record in snapshot.values()),
        }

    async def complete(self, request: ChatRequest) -> AgentResult:
        """非流式调用：主模型不可用时按备用链切换，最后一个模型才做降级/兜底。"""

        targets = self.candidates(request.model)
        for index, (adapter, upstream) in enumerate(targets):
            is_last = index == len(targets) - 1
            try:
                return await self.loop(adapter, request, fallback_enabled=is_last).run(
                    request.model_copy(update={"model": upstream})
                )
            except AdapterError as exc:
                if is_last or not exc.retryable:
                    raise
        raise AdapterError(503, "upstream_unavailable", "所有候选模型均不可用", retryable=True)

    async def stream(self, request: ChatRequest) -> AsyncIterator[StreamChunk]:
        """流式调用：只在尚未向客户端吐出内容时切换备用模型。"""

        targets = self.candidates(request.model)
        for index, (adapter, upstream) in enumerate(targets):
            is_last = index == len(targets) - 1
            emitted = False
            try:
                async for chunk in self.loop(adapter, request, fallback_enabled=is_last).stream(
                    request.model_copy(update={"model": upstream})
                ):
                    emitted = True
                    yield chunk
                return
            except AdapterError as exc:
                if emitted or is_last or not exc.retryable:
                    raise

    async def sse_stream(self, request: ChatRequest) -> AsyncIterator[str]:
        """把统一增量逐条编码成 OpenAI 兼容的 SSE 帧，最后补 [DONE]。"""

        chunk_id = f"chatcmpl-{uuid.uuid4().hex}"
        created = int(time.time())
        try:
            async for chunk in self.stream(request):
                if chunk.kind == "usage":
                    yield sse(self.frame(chunk_id, created, request.model, usage=chunk.data))
                elif chunk.kind == "finish":
                    yield sse(self.frame(chunk_id, created, request.model, finish_reason=chunk.data))
                elif chunk.kind == "tool_call":
                    yield sse(self.frame(chunk_id, created, request.model, delta={"tool_calls": [chunk.data]}))
                elif chunk.kind == "reasoning":
                    # 思维链字段沿用 DeepSeek 的命名，客户端不认识时可直接忽略。
                    yield sse(self.frame(chunk_id, created, request.model, delta={"reasoning_content": chunk.data}))
                else:
                    yield sse(self.frame(chunk_id, created, request.model, delta={"content": chunk.data}))
        except AdapterError as exc:
            # 流已经开始，只能用错误帧告知客户端，不能改 HTTP 状态码。
            yield sse(
                {
                    "error": {
                        "message": exc.message,
                        "type": exc.code,
                        "code": exc.code,
                        "requires_authorization": exc.auth_required,
                    }
                }
            )
        yield "data: [DONE]\n\n"

    @staticmethod
    def frame(
        chunk_id: str,
        created: int,
        model: str,
        *,
        delta: dict[str, Any] | None = None,
        finish_reason: str | None = None,
        usage: Usage | None = None,
    ) -> dict[str, Any]:
        """构造单条 chat.completion.chunk；纯用量帧不带 choices。"""

        payload: dict[str, Any] = {
            "id": chunk_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [] if usage is not None and delta is None else [
                {"index": 0, "delta": delta or {}, "finish_reason": finish_reason}
            ],
        }
        if usage is not None:
            payload["usage"] = {
                "prompt_tokens": usage.prompt_tokens,
                "completion_tokens": usage.completion_tokens,
                "total_tokens": usage.total_tokens,
            }
        return payload

    @staticmethod
    def completion_payload(model: str, result: AgentResult) -> dict[str, Any]:
        """非流式响应体，结构与 OpenAI chat.completion 一致。"""

        payload: dict[str, Any] = {
            "id": f"chatcmpl-{uuid.uuid4().hex}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": result.content},
                    "finish_reason": "stop",
                }
            ],
        }
        if result.usage is not None:
            payload["usage"] = {
                "prompt_tokens": result.usage.prompt_tokens,
                "completion_tokens": result.usage.completion_tokens,
                "total_tokens": result.usage.total_tokens,
            }
        return payload

    async def aclose(self) -> None:
        for adapter in self._adapters.values():
            await adapter.aclose()
        self._adapters.clear()


_gateway: Gateway | None = None


def get_gateway() -> Gateway:
    """进程内单例，首次访问时加载配置。"""

    global _gateway
    if _gateway is None:
        _gateway = Gateway(load_settings())
    return _gateway


async def close_gateway() -> None:
    global _gateway
    if _gateway is not None:
        await _gateway.aclose()
        _gateway = None
