"""Tool Runtime：把模型的候选动作收进确定性执行边界。

顺序固定为：
接收 Tool Call → 校验工具与参数 → 读取可信身份并授权 → 风险/重试判断
→ 执行 handler → 校验 Output → 生成带原始 tool_call_id 的 Tool Result → 写 Trace & Audit
"""

from __future__ import annotations

import asyncio
import copy
import json
import time
import uuid
from collections import OrderedDict, deque
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Iterable

from pydantic import ValidationError

from .contracts import (
    RETRYABLE_CODES,
    AgentTool,
    ExecutionContext,
    RiskLevel,
    StrictModel,
    ToolCall,
    ToolError,
    ToolErrorCode,
    ToolFailure,
    ToolResultMessage,
    format_validation_error,
)


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


@dataclass(frozen=True)
class TraceEvent:
    seq: int
    at: str
    stage: str
    status: str
    tool: str
    tool_call_id: str
    detail: str
    duration_ms: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "at": self.at,
            "stage": self.stage,
            "status": self.status,
            "tool": self.tool,
            "tool_call_id": self.tool_call_id,
            "detail": self.detail,
            "duration_ms": self.duration_ms,
        }


class TraceStore:
    """内存 Trace：每个 trace_id 一条时间线，保留最近 N 条。"""

    def __init__(self, max_traces: int = 200) -> None:
        self._max = max_traces
        self._traces: OrderedDict[str, dict[str, Any]] = OrderedDict()

    def append(
        self,
        trace_id: str,
        *,
        stage: str,
        status: str,
        tool: str,
        tool_call_id: str,
        detail: str,
        duration_ms: float | None = None,
        actor: str | None = None,
    ) -> None:
        trace = self._traces.get(trace_id)
        if trace is None:
            trace = {
                "trace_id": trace_id,
                "created_at": _now_iso(),
                "actor": actor or "",
                "events": [],
            }
            self._traces[trace_id] = trace
            while len(self._traces) > self._max:
                self._traces.popitem(last=False)
        event = TraceEvent(
            seq=len(trace["events"]) + 1,
            at=_now_iso(),
            stage=stage,
            status=status,
            tool=tool,
            tool_call_id=tool_call_id,
            detail=detail,
            duration_ms=duration_ms,
        )
        trace["events"].append(event.to_dict())
        trace["updated_at"] = _now_iso()
        self._traces.move_to_end(trace_id)

    def get(self, trace_id: str) -> dict[str, Any] | None:
        trace = self._traces.get(trace_id)
        return copy.deepcopy(trace) if trace else None

    def recent(self, limit: int = 20) -> list[dict[str, Any]]:
        items = list(self._traces.values())[-limit:]
        return [copy.deepcopy(item) for item in reversed(items)]


class AuditLog:
    """内存审计：记录谁在什么 trace 下调用了什么工具、结果如何、是否被拒绝。"""

    def __init__(self, max_records: int = 300) -> None:
        self._records: deque[dict[str, Any]] = deque(maxlen=max_records)

    def record(
        self,
        *,
        trace_id: str,
        tool_call_id: str,
        tool: str,
        actor: str,
        role: str,
        source: str,
        status: str,
        arguments: Any,
        duration_ms: float,
        error_code: str | None = None,
    ) -> dict[str, Any]:
        entry = {
            "id": f"aud_{uuid.uuid4().hex[:10]}",
            "at": _now_iso(),
            "trace_id": trace_id,
            "tool_call_id": tool_call_id,
            "tool": tool,
            "actor": actor,
            "role": role,
            "source": source,
            "status": status,
            "error_code": error_code,
            "duration_ms": round(duration_ms, 2),
            "arguments": arguments,
        }
        self._records.appendleft(entry)
        return entry

    def recent(self, limit: int = 50) -> list[dict[str, Any]]:
        return list(self._records)[:limit]


class ToolRegistry:
    """工具注册表。模型侧只拿到 snapshot() 产出的公开 Schema。"""

    def __init__(self) -> None:
        self._tools: dict[str, AgentTool] = {}

    def register(self, tool: AgentTool) -> None:
        name = tool.definition.name
        if name in self._tools:
            raise ValueError(f"工具已注册：{name}")
        self._tools[name] = tool

    def get(self, name: str) -> AgentTool | None:
        return self._tools.get(name)

    def list_tools(self) -> list[AgentTool]:
        return list(self._tools.values())

    def names(self) -> list[str]:
        return sorted(self._tools)

    def snapshot(self) -> tuple[dict[str, Any], ...]:
        """冻结当前可见工具：一次 Agent 运行内模型与 Runtime 使用同一版本。"""
        return tuple(
            copy.deepcopy(tool.definition.to_model_tool())
            for tool in self._tools.values()
        )

    def describe(self) -> list[dict[str, Any]]:
        return [tool.definition.to_public_dict() for tool in self._tools.values()]


class ToolRuntime:
    def __init__(
        self,
        registry: ToolRegistry,
        audit: AuditLog | None = None,
        traces: TraceStore | None = None,
    ) -> None:
        self.registry = registry
        self.audit = audit or AuditLog()
        self.traces = traces or TraceStore()
        #: 证据计数器：非法调用时 handler_calls 必须保持为 0
        self.handler_calls: dict[str, int] = {}
        self.rejected = 0

    # -- 对外接口 ---------------------------------------------------------

    async def execute(self, call: ToolCall, ctx: ExecutionContext) -> ToolResultMessage:
        started = time.perf_counter()
        trace_args = {"tool": call.name, "tool_call_id": call.id, "actor": ctx.user_id}

        def trace(stage: str, status: str, detail: str, duration_ms: float | None = None) -> None:
            self.traces.append(
                ctx.trace_id, stage=stage, status=status, detail=detail, duration_ms=duration_ms, **trace_args
            )

        trace("received", "ok", f"arguments={_short(call.arguments)}")

        tool = self.registry.get(call.name)
        if tool is None:
            return self._reject(
                call, ctx, started, trace,
                ToolError.of(
                    ToolErrorCode.TOOL_NOT_FOUND,
                    f"工具不存在：{call.name}",
                    "只能调用当前可见工具列表中的工具",
                ),
            )

        try:
            payload = call.parse_arguments()
        except ValueError as exc:
            return self._reject(
                call, ctx, started, trace,
                ToolError.of(ToolErrorCode.INVALID_ARGUMENT, str(exc), "请修正 JSON 参数后重试"),
            )

        try:
            params: StrictModel = tool.definition.input_model.model_validate(payload)
        except ValidationError as exc:
            return self._reject(
                call, ctx, started, trace,
                ToolError.of(
                    ToolErrorCode.INVALID_ARGUMENT,
                    f"参数未通过 Input Schema：{format_validation_error(exc)}",
                    "只允许填写公开 Schema 中的字段，且类型必须一致",
                ),
                arguments=payload,
            )
        trace("input_validated", "ok", f"参数通过 {tool.definition.input_model.__name__} 校验")

        if tool.definition.permission and tool.definition.permission not in ctx.permissions:
            return self._reject(
                call, ctx, started, trace,
                ToolError.of(
                    ToolErrorCode.PERMISSION_DENIED,
                    f"角色 {ctx.role} 缺少权限 {tool.definition.permission}",
                    "不要重试同一调用；提示用户切换身份或联系管理员",
                ),
                arguments=payload,
            )

        if tool.definition.risk is RiskLevel.HIGH and call.name not in ctx.approvals:
            return self._reject(
                call, ctx, started, trace,
                ToolError.of(
                    ToolErrorCode.APPROVAL_REQUIRED,
                    "该工具属于高风险操作，缺少人工审批记录",
                    "进入人工确认流程后再重试",
                ),
                arguments=payload,
            )
        trace(
            "authorized",
            "ok",
            f"permission={tool.definition.permission} risk={tool.definition.risk.value}",
        )

        attempts = tool.definition.max_attempts if tool.definition.idempotent else 1
        error: ToolError | None = None
        output: StrictModel | None = None

        for attempt in range(1, attempts + 1):
            exec_started = time.perf_counter()
            self.handler_calls[call.name] = self.handler_calls.get(call.name, 0) + 1
            try:
                output = await asyncio.wait_for(
                    tool.handler(params, ctx), timeout=tool.definition.timeout_s
                )
                error = None
            except (asyncio.TimeoutError, TimeoutError):
                error = ToolError.of(
                    ToolErrorCode.TIMEOUT,
                    f"工具执行超过 {tool.definition.timeout_s}s",
                    "只读工具可在预算内重试",
                )
            except ToolFailure as exc:
                error = exc.error
            except Exception as exc:  # noqa: BLE001 - handler 内部异常统一归一化
                error = ToolError.of(
                    ToolErrorCode.UPSTREAM_ERROR,
                    f"{type(exc).__name__}: {exc}",
                    "属于瞬时故障，可在预算内重试",
                )
            exec_ms = (time.perf_counter() - exec_started) * 1000

            if error is None:
                trace("executed", "ok", f"handler 返回 {type(output).__name__}", round(exec_ms, 2))
                break

            trace(
                "executed",
                "error",
                f"attempt {attempt}/{attempts} 失败：{error.code.value} {error.message}",
                round(exec_ms, 2),
            )
            can_retry = (
                error.code in RETRYABLE_CODES
                and tool.definition.idempotent
                and attempt < attempts
            )
            if not can_retry:
                break
            trace("retry", "warn", f"幂等只读工具，准备第 {attempt + 1} 次尝试")

        if error is not None or output is None:
            return self._finish(
                call, ctx, started, trace, ok=False,
                error=error or ToolError.of(ToolErrorCode.UPSTREAM_ERROR, "未知失败"),
                content=None,
            )

        try:
            validated = tool.definition.output_model.model_validate(output)
        except ValidationError as exc:
            return self._finish(
                call, ctx, started, trace, ok=False,
                error=ToolError.of(
                    ToolErrorCode.INVALID_OUTPUT,
                    f"handler 返回不符合 Output Schema：{format_validation_error(exc)}",
                    "这是实现缺陷，不应让模型猜字段",
                    retryable=False,
                ),
                content=None,
            )
        trace("output_validated", "ok", f"结果通过 {tool.definition.output_model.__name__} 校验")

        return self._finish(call, ctx, started, trace, ok=True, error=None, content=validated)

    async def execute_batch(
        self, calls: Iterable[ToolCall], ctx: ExecutionContext
    ) -> list[ToolResultMessage]:
        """并行执行一批调用：调用 ID 跟着协程走，不按完成顺序猜结果。"""

        async def bound(call: ToolCall) -> tuple[str, ToolResultMessage]:
            result = await self.execute(call, ctx)
            return call.id, result

        tasks = [asyncio.create_task(bound(call)) for call in calls]
        results: list[ToolResultMessage] = []
        for task in asyncio.as_completed(tasks):
            call_id, result = await task
            if result.tool_call_id != call_id:
                raise RuntimeError("tool_call_id 与执行对象错配")
            results.append(result)
        return results

    # -- 内部 -------------------------------------------------------------

    def _reject(
        self,
        call: ToolCall,
        ctx: ExecutionContext,
        started: float,
        trace,
        error: ToolError,
        arguments: Any = None,
    ) -> ToolResultMessage:
        self.rejected += 1
        trace("rejected", "error", f"{error.code.value}：{error.message}")
        return self._finish(
            call, ctx, started, trace, ok=False, error=error, content=None, arguments=arguments
        )

    def _finish(
        self,
        call: ToolCall,
        ctx: ExecutionContext,
        started: float,
        trace,
        *,
        ok: bool,
        error: ToolError | None,
        content: StrictModel | None,
        arguments: Any = None,
    ) -> ToolResultMessage:
        duration_ms = (time.perf_counter() - started) * 1000
        if ok and content is not None:
            body = content.model_dump()
            trace("completed", "ok", f"Tool Result 已生成（tool_call_id={call.id}）", round(duration_ms, 2))
        else:
            assert error is not None
            body = {"error": error.model_dump()}
            trace("completed", "error", f"结构化错误 {error.code.value}", round(duration_ms, 2))

        trace("audited", "ok", "审计已落库", round(duration_ms, 2))
        self.audit.record(
            trace_id=ctx.trace_id,
            tool_call_id=call.id,
            tool=call.name,
            actor=ctx.user_id,
            role=ctx.role,
            source=ctx.source,
            status="ok" if ok else "rejected",
            arguments=arguments if arguments is not None else _safe_json(call.arguments),
            duration_ms=duration_ms,
            error_code=error.code.value if error else None,
        )
        return ToolResultMessage(
            tool_call_id=call.id,
            name=call.name,
            ok=ok,
            content=json.dumps(body, ensure_ascii=False),
            duration_ms=round(duration_ms, 2),
            error=error,
        )


def _short(text: str, limit: int = 240) -> str:
    text = text or ""
    return text if len(text) <= limit else text[:limit] + "…"


def _safe_json(text: str) -> Any:
    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return text
