"""对外 API 的请求模型，字段与 OpenAI Chat Completions 对齐。"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from app.adapters import ChatRequest


class Message(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: str | None = None
    name: str | None = None
    tool_call_id: str | None = None
    tool_calls: list[dict[str, Any]] | None = None


class ChatCompletionRequest(BaseModel):
    model: str
    messages: list[Message] = Field(min_length=1)
    # 网关默认流式返回；显式传 false 才走一次性 JSON。
    stream: bool = True
    tools: list[dict[str, Any]] | None = None
    tool_choice: str | None = None
    temperature: float | None = None
    max_tokens: int | None = None
    # 统一的模型输出结构（JSON Schema），传入后各适配器会转成厂商原生约束。
    response_schema: dict[str, Any] | None = None

    def to_chat_request(self) -> ChatRequest:
        """转成适配器使用的统一请求，丢掉客户端没填的可选字段。"""

        return ChatRequest(
            model=self.model,
            messages=tuple(message.model_dump(exclude_none=True) for message in self.messages),
            stream=self.stream,
            tools=tuple(self.tools or ()),
            tool_choice=self.tool_choice,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            response_schema=self.response_schema,
        )
