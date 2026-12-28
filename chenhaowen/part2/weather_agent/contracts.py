"""工具契约层。

这里只放"协议"，不放执行：模型能看到名称、描述、Input Schema；
handler、权限要求、风险等级和重试策略只留在应用侧，绝不出现在 to_model_tool() 的结果里。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import Enum
from typing import Any, Awaitable, Callable, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator


class StrictModel(BaseModel):
    """严格模型：拒绝额外字段，禁止隐式类型转换。

    模型生成的 arguments 是不可信输入，任何多出来的字段（例如 user_id、approved）
    都必须在这一层被拒绝，而不是进入 handler 后被悄悄忽略。
    """

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


# ---------------------------------------------------------------------------
# Input Schema：模型 -> Runtime
# ---------------------------------------------------------------------------


class WeatherQueryInput(StrictModel):
    city: str = Field(
        min_length=1,
        max_length=40,
        description="城市名称，支持中文或英文，例如：上海、东京、San Francisco",
    )
    days: int = Field(default=3, ge=1, le=7, description="预报天数，取值 1-7")
    unit: Literal["celsius", "fahrenheit"] = Field(
        default="celsius", description="温度单位"
    )

    @model_validator(mode="after")
    def _check_city(self) -> "WeatherQueryInput":
        if any(ch in self.city for ch in "\r\n\t"):
            raise ValueError("city 不能包含换行或制表符")
        if not self.city.strip():
            raise ValueError("city 不能为空白")
        return self


# ---------------------------------------------------------------------------
# Output Schema：业务系统 -> Agent
# ---------------------------------------------------------------------------


class CurrentWeather(StrictModel):
    observed_at: str
    temperature: float
    feels_like: float
    humidity: int
    wind_speed: float
    precipitation_probability: int
    weather_code: int
    condition: str
    icon: str


class HourlyPoint(StrictModel):
    time: str
    temperature: float
    precipitation_probability: int
    weather_code: int
    condition: str


class DailyPoint(StrictModel):
    date: str
    temp_max: float
    temp_min: float
    precipitation_probability: int
    weather_code: int
    condition: str
    icon: str


class WeatherQueryOutput(StrictModel):
    city: str
    region: str
    country: str
    timezone: str
    latitude: float
    longitude: float
    unit: Literal["celsius", "fahrenheit"]
    current: CurrentWeather
    hourly: list[HourlyPoint]
    daily: list[DailyPoint]
    source: Literal["open-meteo", "fixture"]
    fetched_at: str


# ---------------------------------------------------------------------------
# Error Schema：失败 -> 下一轮决策
# ---------------------------------------------------------------------------


class ToolErrorCode(str, Enum):
    INVALID_ARGUMENT = "INVALID_ARGUMENT"
    PERMISSION_DENIED = "PERMISSION_DENIED"
    APPROVAL_REQUIRED = "APPROVAL_REQUIRED"
    NOT_FOUND = "NOT_FOUND"
    TIMEOUT = "TIMEOUT"
    UPSTREAM_ERROR = "UPSTREAM_ERROR"
    INVALID_OUTPUT = "INVALID_OUTPUT"
    TOOL_NOT_FOUND = "TOOL_NOT_FOUND"


#: 只有瞬时故障才允许 Runtime 用同样的参数重试；权限与参数错误绝不重试。
RETRYABLE_CODES = frozenset({ToolErrorCode.TIMEOUT, ToolErrorCode.UPSTREAM_ERROR})


class ToolError(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: ToolErrorCode
    message: str
    retryable: bool
    hint: str | None = None

    @classmethod
    def of(
        cls,
        code: ToolErrorCode,
        message: str,
        hint: str | None = None,
        retryable: bool | None = None,
    ) -> "ToolError":
        return cls(
            code=code,
            message=message,
            retryable=code in RETRYABLE_CODES if retryable is None else retryable,
            hint=hint,
        )


class ToolFailure(Exception):
    """handler / 数据源内部抛出的结构化失败。

    ToolError 只是可序列化的协议对象，不是异常；Runtime 捕获 ToolFailure 后
    统一转成带 tool_call_id 的 Tool Result。
    """

    def __init__(self, error: ToolError) -> None:
        super().__init__(error.message)
        self.error = error

    @classmethod
    def of(
        cls,
        code: ToolErrorCode,
        message: str,
        hint: str | None = None,
        retryable: bool | None = None,
    ) -> "ToolFailure":
        return cls(ToolError.of(code, message, hint, retryable))


# ---------------------------------------------------------------------------
# ToolCall / ToolResult：模型提议与 Runtime 回写
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ToolCall:
    """模型提出的候选动作。id 用于把结果和调用绑定，arguments 是未经校验的 JSON 字符串。"""

    id: str
    name: str
    arguments: str

    def parse_arguments(self) -> dict[str, Any]:
        """仅做"是不是合法 JSON 对象"的语法解析，不做业务校验。"""
        try:
            payload = json.loads(self.arguments or "{}")
        except json.JSONDecodeError as exc:
            raise ValueError(f"arguments 不是合法 JSON：{exc.msg}") from exc
        if not isinstance(payload, dict):
            raise ValueError("arguments 必须是 JSON 对象")
        return payload


@dataclass(frozen=True)
class ToolResultMessage:
    """写回模型的消息。tool_call_id 必须与原调用完全一致，无论成功还是失败。"""

    tool_call_id: str
    name: str
    ok: bool
    content: str
    duration_ms: float
    error: ToolError | None = None

    def to_message(self) -> dict[str, Any]:
        return {
            "role": "tool",
            "tool_call_id": self.tool_call_id,
            "name": self.name,
            "content": self.content,
        }


# ---------------------------------------------------------------------------
# 工具定义与装配（应用侧，模型不可见）
# ---------------------------------------------------------------------------


class RiskLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


@dataclass(frozen=True)
class ToolDefinition:
    name: str
    description: str
    input_model: type[StrictModel]
    output_model: type[StrictModel]
    permission: str
    risk: RiskLevel
    timeout_s: float
    idempotent: bool
    max_attempts: int = 1

    def to_model_tool(self) -> dict[str, Any]:
        """只输出模型选择工具所需的三样东西：name、description、parameters。"""
        schema = self.input_model.model_json_schema()
        schema.pop("title", None)
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": schema,
            },
        }

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "permission": self.permission,
            "risk": self.risk.value,
            "timeout_s": self.timeout_s,
            "idempotent": self.idempotent,
            "max_attempts": self.max_attempts,
            "input_schema": self.input_model.model_json_schema(),
            "output_schema": self.output_model.model_json_schema(),
        }


Handler = Callable[[Any, "ExecutionContext"], Awaitable[StrictModel]]


@dataclass(frozen=True)
class AgentTool:
    """Runtime 可执行的工具：定义 + 私有 handler。handler 永远不会发给模型。"""

    definition: ToolDefinition
    handler: Handler


@dataclass(frozen=True)
class ExecutionContext:
    """可信上下文：由登录态或服务间身份生成，模型不能填写。"""

    user_id: str
    role: str
    tenant: str
    permissions: frozenset[str]
    trace_id: str
    source: Literal["web", "cli", "model", "test"] = "web"
    approvals: frozenset[str] = frozenset()


#: 角色到权限的映射放在服务端，不来自模型参数。
ROLE_PERMISSIONS: dict[str, frozenset[str]] = {
    "viewer": frozenset({"weather:read"}),
    "analyst": frozenset({"weather:read", "weather:export"}),
    "admin": frozenset({"weather:read", "weather:export", "weather:admin"}),
    "guest": frozenset(),
}


def build_context(
    user_id: str,
    role: str,
    trace_id: str,
    source: Literal["web", "cli", "model", "test"] = "web",
    tenant: str = "default",
    approvals: frozenset[str] = frozenset(),
) -> ExecutionContext:
    return ExecutionContext(
        user_id=user_id,
        role=role,
        tenant=tenant,
        permissions=ROLE_PERMISSIONS.get(role, frozenset()),
        trace_id=trace_id,
        source=source,
        approvals=approvals,
    )


def format_validation_error(exc: ValidationError) -> str:
    parts: list[str] = []
    for err in exc.errors()[:5]:
        location = ".".join(str(item) for item in err["loc"]) or "<root>"
        parts.append(f"{location}: {err['msg']}")
    return "；".join(parts)
