"""最小 Agent Loop：模型提出 Tool Call，Runtime 执行，结果带 tool_call_id 回写。

只支持 OpenAI Compatible Chat Completions：
DeepSeek 官方 API 与本地 Ollama 的 /v1 端点都可以接。
"""

from __future__ import annotations

import json
import os
import uuid
from dataclasses import dataclass, field
from typing import Any

import httpx

from .contracts import ExecutionContext, ToolCall
from .runtime import ToolRegistry, ToolRuntime


class LLMNotConfigured(RuntimeError):
    """没有配置模型凭据时抛出，由上层转成可读提示。"""


@dataclass(frozen=True)
class LLMSettings:
    base_url: str
    api_key: str | None
    model: str
    temperature: float = 0.2
    timeout_s: float = 60.0

    @classmethod
    def from_env(cls) -> "LLMSettings":
        return cls(
            base_url=os.getenv("LLM_BASE_URL", "https://api.deepseek.com/v1").rstrip("/"),
            api_key=os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY") or None,
            model=os.getenv("LLM_MODEL", "deepseek-chat"),
            temperature=float(os.getenv("LLM_TEMPERATURE", "0.2")),
        )

    @property
    def configured(self) -> bool:
        return bool(self.api_key)


@dataclass
class ToolCallTrace:
    tool_call_id: str
    name: str
    arguments: str
    ok: bool
    duration_ms: float
    result: Any = None
    error: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool_call_id": self.tool_call_id,
            "name": self.name,
            "arguments": self.arguments,
            "ok": self.ok,
            "duration_ms": self.duration_ms,
            "result": self.result,
            "error": self.error,
        }


@dataclass
class AgentRunResult:
    answer: str
    model: str
    turns: int
    trace_id: str
    tool_calls: list[ToolCallTrace] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "answer": self.answer,
            "model": self.model,
            "turns": self.turns,
            "trace_id": self.trace_id,
            "tool_calls": [item.to_dict() for item in self.tool_calls],
            "usage": self.usage,
        }


SYSTEM_PROMPT = (
    "你是一个天气助手。用户询问天气时必须调用 get_weather 工具获取真实数据，"
    "不要编造温度、湿度或降水概率。工具返回结构化错误时，根据 error.code 决定下一步："
    "INVALID_ARGUMENT 可以修正参数后重试；PERMISSION_DENIED / APPROVAL_REQUIRED 必须停止并说明原因；"
    "TIMEOUT / UPSTREAM_ERROR 最多再试一次；INVALID_OUTPUT 直接告知用户工具不可用。"
    "最终回答用中文，先给结论，再给出行建议。"
)


class AgentLoop:
    def __init__(
        self,
        runtime: ToolRuntime,
        registry: ToolRegistry,
        settings: LLMSettings | None = None,
    ) -> None:
        self.runtime = runtime
        self.registry = registry
        self.settings = settings or LLMSettings.from_env()

    async def run(
        self, message: str, ctx: ExecutionContext, max_turns: int = 4
    ) -> AgentRunResult:
        if not self.settings.configured:
            raise LLMNotConfigured(
                "未配置模型凭据：设置 LLM_API_KEY（DeepSeek）或指向本地 Ollama 的 /v1 端点"
            )

        tools = list(self.registry.snapshot())
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": message},
        ]
        calls: list[ToolCallTrace] = []
        usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        answer = ""
        turn = 0

        for turn in range(1, max_turns + 1):
            payload = await self._chat(messages, tools)
            choice = (payload.get("choices") or [{}])[0]
            assistant = choice.get("message") or {}
            self._accumulate_usage(usage, payload.get("usage") or {})

            raw_calls = assistant.get("tool_calls") or []
            message: dict[str, Any] = {
                "role": "assistant",
                "content": assistant.get("content") or "",
            }
            if raw_calls:
                message["tool_calls"] = raw_calls
            messages.append(message)
            if not raw_calls:
                answer = (assistant.get("content") or "").strip()
                break

            parsed = [
                ToolCall(
                    id=str(item.get("id") or f"call_{uuid.uuid4().hex[:8]}"),
                    name=str((item.get("function") or {}).get("name") or ""),
                    arguments=str((item.get("function") or {}).get("arguments") or "{}"),
                )
                for item in raw_calls
            ]
            results = await self.runtime.execute_batch(parsed, ctx)
            # 并行完成顺序不可靠，按 tool_call_id 取回自己那份结果
            by_id = {result.tool_call_id: result for result in results}
            for call in parsed:
                result = by_id[call.id]
                messages.append(result.to_message())
                body = _loads(result.content)
                calls.append(
                    ToolCallTrace(
                        tool_call_id=result.tool_call_id,
                        name=call.name,
                        arguments=call.arguments,
                        ok=result.ok,
                        duration_ms=result.duration_ms,
                        result=None if not result.ok else body,
                        error=None if result.ok else body.get("error"),
                    )
                )
        else:
            answer = answer or "工具调用轮次已达上限，请缩小问题范围后重试。"

        return AgentRunResult(
            answer=answer,
            model=self.settings.model,
            turns=turn,
            trace_id=ctx.trace_id,
            tool_calls=calls,
            usage=usage,
        )

    async def _chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> dict[str, Any]:
        headers = {"Content-Type": "application/json"}
        if self.settings.api_key:
            headers["Authorization"] = f"Bearer {self.settings.api_key}"
        body: dict[str, Any] = {
            "model": self.settings.model,
            "messages": messages,
            "temperature": self.settings.temperature,
        }
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        url = f"{self.settings.base_url}/chat/completions"
        try:
            async with httpx.AsyncClient(timeout=self.settings.timeout_s) as client:
                resp = await client.post(url, headers=headers, json=body)
                resp.raise_for_status()
                return resp.json()
        except httpx.HTTPStatusError as exc:
            detail = exc.response.text[:300]
            raise RuntimeError(f"模型接口返回 {exc.response.status_code}：{detail}") from exc
        except httpx.HTTPError as exc:
            raise RuntimeError(f"模型接口不可用：{exc}") from exc

    @staticmethod
    def _accumulate_usage(acc: dict[str, int], usage: dict[str, Any]) -> None:
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            value = usage.get(key)
            if isinstance(value, int):
                acc[key] = acc.get(key, 0) + value


def _loads(text: str) -> dict[str, Any]:
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return {"raw": text}
    return data if isinstance(data, dict) else {"raw": data}
