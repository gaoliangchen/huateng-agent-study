"""适配器基类与统一数据结构。

网关内部只使用这里定义的 ChatRequest / ChatResponse / StreamChunk，
各厂商的协议差异全部收敛到 app/adapters 下的具体适配器。
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Iterable
from typing import Any, Literal

import httpx
from pydantic import BaseModel, ConfigDict


class Usage(BaseModel):
    """一次调用的 Token 用量；上游没给时保持 None，不伪造为 0。"""

    model_config = ConfigDict(frozen=True)

    prompt_tokens: int
    completion_tokens: int

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class ChatRequest(BaseModel):
    """统一请求；messages 沿用 OpenAI 消息格式，适配器只做必要转换。"""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model: str
    messages: tuple[dict[str, Any], ...]
    stream: bool = False
    tools: tuple[dict[str, Any], ...] = ()
    tool_choice: str | None = None
    temperature: float | None = None
    max_tokens: int | None = None
    # 统一的模型输出结构（JSON Schema）；为 None 时按自由文本输出。
    response_schema: dict[str, Any] | None = None


class ChatResponse(BaseModel):
    """统一非流式响应。"""

    model_config = ConfigDict(frozen=True)

    content: str | None = None
    tool_calls: tuple[dict[str, Any], ...] = ()
    finish_reason: str = "stop"
    usage: Usage | None = None


class StreamChunk(BaseModel):
    """统一流式增量：content / reasoning / tool_call / finish / usage。"""

    model_config = ConfigDict(frozen=True)

    kind: Literal["content", "reasoning", "tool_call", "finish", "usage"]
    data: Any = None


class AdapterError(Exception):
    """适配器统一异常；message 面向客户端，不透出上游原始报文。"""

    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
        *,
        retryable: bool = False,
        retry_after: str | None = None,
        auth_required: bool = False,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.retryable = retryable
        self.retry_after = retry_after
        # 权限不足时置真：调用方应拒绝请求或重新授权，而不是重试。
        self.auth_required = auth_required


def parse_usage(
    data: Any,
    prompt_key: str = "prompt_tokens",
    completion_key: str = "completion_tokens",
) -> Usage | None:
    """两个计数都存在时才生成用量；字段名可由适配器指定。"""

    if not isinstance(data, dict):
        return None
    prompt = data.get(prompt_key)
    completion = data.get(completion_key)
    if isinstance(prompt, int) and isinstance(completion, int):
        return Usage(prompt_tokens=prompt, completion_tokens=completion)
    return None


def map_finish_reason(reason: str | None, mapping: dict[str, str]) -> str:
    """把厂商的结束原因翻译成统一取值，未知时按正常结束处理。"""

    if not reason:
        return "stop"
    return mapping.get(reason, "stop")


def upstream_error(response: httpx.Response) -> AdapterError:
    """把上游 HTTP 失败统一成网关错误。"""

    status = response.status_code
    if status == 400:
        try:
            error = response.json().get("error") or {}
            code = error.get("code") or error.get("type")
            if code == "context_length_exceeded":
                return AdapterError(400, "context_length_exceeded", "上游上下文长度超限")
        except (ValueError, AttributeError):
            pass
    if status in (401, 403):
        # 权限不足不重试也不兜底：直接让调用方处理授权。
        return AdapterError(403, "permission_denied", "上游鉴权失败，请重新授权或检查密钥", auth_required=True)
    if status == 404:
        return AdapterError(404, "model_not_found", "上游模型不存在")
    if status == 429:
        return AdapterError(429, "upstream_rate_limited", "上游限流", retryable=True, retry_after=response.headers.get("retry-after"))
    if status in (408, 504):
        return AdapterError(504, "upstream_timeout", "上游超时", retryable=True)
    if status >= 500:
        return AdapterError(503, "upstream_unavailable", "上游不可用", retryable=True)
    return AdapterError(502, "upstream_error", "上游拒绝了请求")


async def sse_frames(response: httpx.Response) -> AsyncIterator[tuple[str, dict]]:
    """把 SSE 行流解析成 (事件名, JSON 数据)；空行代表一个事件结束。"""

    event = "message"
    buffer: list[str] = []
    async for line in response.aiter_lines():
        if not line:
            if buffer:
                payload = "\n".join(buffer)
                if payload == "[DONE]":
                    return
                try:
                    yield event, json.loads(payload)
                except json.JSONDecodeError as exc:
                    raise AdapterError(502, "upstream_error", "上游 SSE 事件格式异常") from exc
            event, buffer = "message", []
        elif line.startswith("event:"):
            event = line[6:].strip()
        elif line.startswith("data:"):
            buffer.append(line[5:].strip())
    # 部分上游最后一个事件不带结尾空行，这里补处理。
    if buffer:
        try:
            yield event, json.loads("\n".join(buffer))
        except json.JSONDecodeError as exc:
            raise AdapterError(502, "upstream_error", "上游 SSE 事件格式异常") from exc


class BaseAdapter(ABC):
    """所有厂商适配器的公共骨架：负责 HTTP 收发、错误映射与流式框架。

    子类只需要实现 payload / parse_response / parse_stream_chunk，
    需要特殊协议时再覆盖 url、headers 或 iter_stream。
    """

    name = "base"
    path = "/chat/completions"
    default_base_url = ""
    timeout = 60.0

    def __init__(
        self,
        api_key: str = "",
        base_url: str | None = None,
        *,
        timeout: float | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        """外部可注入 client，便于复用连接池或在测试中替换为模拟上游。"""

        self.api_key = api_key
        self.base_url = (base_url or self.default_base_url).rstrip("/")
        self.timeout = timeout or self.timeout
        self._client = client or httpx.AsyncClient(timeout=self.timeout)

    async def aclose(self) -> None:
        await self._client.aclose()

    async def __aenter__(self) -> "BaseAdapter":
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.aclose()

    def url(self, request: ChatRequest, stream: bool) -> str:
        return self.base_url + self.path

    def headers(self) -> dict[str, str]:
        return {}

    @abstractmethod
    def payload(self, request: ChatRequest) -> dict[str, Any]:
        """把统一请求转换成厂商要求的 JSON 请求体。"""

    @abstractmethod
    def parse_response(self, data: dict[str, Any], request: ChatRequest) -> ChatResponse:
        """把厂商的非流式响应转换成统一结果；request 用于判断结构化输出等模式。"""

    def parse_stream_chunk(self, event: str, data: dict[str, Any], state: dict[str, Any]) -> Iterable[StreamChunk]:
        """把单条上游流式事件转换成若干统一增量；state 用于跨事件累积。"""

        return ()

    def new_stream_state(self) -> dict[str, Any]:
        return {}

    async def complete(self, request: ChatRequest) -> ChatResponse:
        """发起一次非流式请求。"""

        request = request.model_copy(update={"stream": False})
        try:
            response = await self._client.post(
                self.url(request, False),
                json=self.payload(request),
                headers=self.headers(),
            )
        except httpx.TimeoutException as exc:
            raise AdapterError(504, "upstream_timeout", "上游超时", retryable=True) from exc
        except httpx.RequestError as exc:
            raise AdapterError(503, "upstream_unavailable", "上游连接失败", retryable=True) from exc
        if response.is_error:
            raise upstream_error(response)
        try:
            return self.parse_response(response.json(), request)
        except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
            raise AdapterError(502, "upstream_error", "上游响应格式异常") from exc

    async def stream(self, request: ChatRequest) -> AsyncIterator[StreamChunk]:
        """发起流式请求，逐块产出统一增量。"""

        request = request.model_copy(update={"stream": True})
        try:
            async with self._client.stream(
                "POST",
                self.url(request, True),
                json=self.payload(request),
                headers=self.headers(),
            ) as response:
                if response.is_error:
                    # 流式响应体还没读过，直接解析会抛 ResponseNotRead；
                    # 先读出来，错误信息才能映射成 AdapterError 而不是断开连接。
                    await response.aread()
                    raise upstream_error(response)
                async for chunk in self.iter_stream(response, request):
                    yield chunk
        except httpx.TimeoutException as exc:
            raise AdapterError(504, "upstream_timeout", "上游超时", retryable=True) from exc
        except httpx.RequestError as exc:
            raise AdapterError(503, "upstream_unavailable", "上游连接失败", retryable=True) from exc

    async def iter_stream(self, response: httpx.Response, request: ChatRequest) -> AsyncIterator[StreamChunk]:
        """默认按 SSE 解析；非 SSE 协议（如 Ollama 的 NDJSON）可覆盖此方法。"""

        state = self.new_stream_state()
        async for event, data in sse_frames(response):
            if isinstance(data, dict) and data.get("error"):
                raise AdapterError(502, "upstream_error", "上游流式响应失败")
            for chunk in self.parse_stream_chunk(event, data, state):
                yield chunk
