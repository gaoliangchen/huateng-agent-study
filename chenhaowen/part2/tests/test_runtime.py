import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from weather_agent.contracts import (  # noqa: E402
    AgentTool,
    RiskLevel,
    StrictModel,
    ToolCall,
    ToolDefinition,
    WeatherQueryInput,
    WeatherQueryOutput,
    build_context,
)
from weather_agent.data_source import WeatherService  # noqa: E402
from weather_agent.runtime import AuditLog, ToolRegistry, ToolRuntime, TraceStore  # noqa: E402
from weather_agent.weather_tool import WEATHER_TOOL, configure_weather_service  # noqa: E402


@pytest.fixture(autouse=True)
def _offline_source():
    configure_weather_service(WeatherService(source_mode="fixture"))
    yield
    configure_weather_service(WeatherService(source_mode="fixture"))


@pytest.fixture()
def stack():
    registry = ToolRegistry()
    registry.register(WEATHER_TOOL)
    traces = TraceStore()
    runtime = ToolRuntime(registry, audit=AuditLog(), traces=traces)
    return registry, runtime, traces


def _run(coro):
    import asyncio

    return asyncio.run(coro)


def _call(arguments: dict | str, call_id: str = "call_test") -> ToolCall:
    raw = arguments if isinstance(arguments, str) else json.dumps(arguments, ensure_ascii=False)
    return ToolCall(id=call_id, name="get_weather", arguments=raw)


def _ctx(role: str = "viewer", trace_id: str = "tr_test"):
    return build_context("tester", role, trace_id, source="test")


def test_model_tool_json_has_no_handler_or_permission(stack):
    registry, _, _ = stack
    tool = registry.snapshot()[0]
    text = json.dumps(tool, ensure_ascii=False)
    assert set(tool) == {"type", "function"}
    assert set(tool["function"]) == {"name", "description", "parameters"}
    for forbidden in ("handler", "permission", "risk", "user_id", "approved"):
        assert forbidden not in text


def test_extra_identity_field_is_rejected_before_handler(stack):
    _, runtime, _ = stack
    result = _run(runtime.execute(_call({"city": "上海", "user_id": "admin"}), _ctx()))
    assert result.ok is False
    assert result.error.code.value == "INVALID_ARGUMENT"
    assert runtime.handler_calls.get("get_weather", 0) == 0
    assert result.tool_call_id == "call_test"


def test_wrong_type_is_rejected_not_coerced(stack):
    _, runtime, _ = stack
    result = _run(runtime.execute(_call({"city": "上海", "days": "3"}), _ctx()))
    assert result.error.code.value == "INVALID_ARGUMENT"
    assert runtime.handler_calls.get("get_weather", 0) == 0


def test_out_of_range_days_rejected(stack):
    _, runtime, _ = stack
    result = _run(runtime.execute(_call({"city": "上海", "days": 30}), _ctx()))
    assert result.error.code.value == "INVALID_ARGUMENT"
    assert runtime.handler_calls.get("get_weather", 0) == 0


def test_invalid_json_arguments_rejected(stack):
    _, runtime, _ = stack
    result = _run(runtime.execute(_call("{not json"), _ctx()))
    assert result.error.code.value == "INVALID_ARGUMENT"
    assert runtime.handler_calls.get("get_weather", 0) == 0


def test_permission_denied_before_handler(stack):
    _, runtime, _ = stack
    result = _run(runtime.execute(_call({"city": "上海"}), _ctx(role="guest")))
    assert result.error.code.value == "PERMISSION_DENIED"
    assert result.error.retryable is False
    assert runtime.handler_calls.get("get_weather", 0) == 0


def test_unknown_tool_rejected(stack):
    _, runtime, _ = stack
    result = _run(runtime.execute(ToolCall("call_x", "delete_orders", "{}"), _ctx()))
    assert result.error.code.value == "TOOL_NOT_FOUND"
    assert runtime.handler_calls == {}


def test_successful_call_keeps_tool_call_id_and_valid_output(stack):
    _, runtime, traces = stack
    result = _run(runtime.execute(_call({"city": "上海", "days": 4}, call_id="call_ok"), _ctx()))
    assert result.ok is True
    body = json.loads(result.content)
    WeatherQueryOutput.model_validate(body)
    assert body["source"] == "fixture"
    assert len(body["daily"]) == 4
    assert result.tool_call_id == "call_ok"
    assert result.to_message()["tool_call_id"] == "call_ok"
    stages = [event["stage"] for event in traces.get("tr_test")["events"]]
    assert stages[0] == "received"
    for stage in ("input_validated", "authorized", "executed", "output_validated", "completed"):
        assert stage in stages


def test_batch_results_are_bound_by_id(stack):
    _, runtime, _ = stack
    calls = [
        _call({"city": "上海"}, call_id="call_a"),
        _call({"city": "东京"}, call_id="call_b"),
        _call({"city": "上海", "days": 7}, call_id="call_c"),
    ]
    results = _run(runtime.execute_batch(calls, _ctx()))
    mapping = {item.tool_call_id: item for item in results}
    assert set(mapping) == {"call_a", "call_b", "call_c"}
    assert json.loads(mapping["call_b"].content)["city"] == "东京"
    assert len(json.loads(mapping["call_c"].content)["daily"]) == 7


def test_invalid_output_is_normalized(stack):
    class BadOutput(StrictModel):
        temperature: int

    async def broken_handler(params: WeatherQueryInput, ctx) -> dict:
        return {"temperature": "very hot"}

    tool = AgentTool(
        definition=ToolDefinition(
            name="broken_weather",
            description="测试用",
            input_model=WeatherQueryInput,
            output_model=BadOutput,
            permission="weather:read",
            risk=RiskLevel.LOW,
            timeout_s=2.0,
            idempotent=True,
            max_attempts=2,
        ),
        handler=broken_handler,
    )
    registry = ToolRegistry()
    registry.register(tool)
    runtime = ToolRuntime(registry)
    result = _run(
        runtime.execute(ToolCall("call_bad", "broken_weather", json.dumps({"city": "上海"})), _ctx())
    )
    assert result.ok is False
    assert result.error.code.value == "INVALID_OUTPUT"
    assert runtime.handler_calls["broken_weather"] == 1


def test_timeout_retries_only_for_idempotent_tools():
    import asyncio

    async def slow_handler(params, ctx):
        await asyncio.sleep(1.0)
        return {"ok": True}

    async def write_handler(params, ctx):
        await asyncio.sleep(1.0)
        return {"ok": True}

    class DummyOut(StrictModel):
        ok: bool

    idempotent = AgentTool(
        definition=ToolDefinition(
            name="slow_read",
            description="只读",
            input_model=WeatherQueryInput,
            output_model=DummyOut,
            permission="weather:read",
            risk=RiskLevel.LOW,
            timeout_s=0.05,
            idempotent=True,
            max_attempts=2,
        ),
        handler=slow_handler,
    )
    write_tool = AgentTool(
        definition=ToolDefinition(
            name="slow_write",
            description="写操作",
            input_model=WeatherQueryInput,
            output_model=DummyOut,
            permission="weather:read",
            risk=RiskLevel.MEDIUM,
            timeout_s=0.05,
            idempotent=False,
            max_attempts=3,
        ),
        handler=write_handler,
    )
    registry = ToolRegistry()
    registry.register(idempotent)
    registry.register(write_tool)
    runtime = ToolRuntime(registry)

    read_result = _run(runtime.execute(ToolCall("c1", "slow_read", json.dumps({"city": "上海"})), _ctx()))
    assert read_result.error.code.value == "TIMEOUT"
    assert runtime.handler_calls["slow_read"] == 2

    write_result = _run(
        runtime.execute(ToolCall("c2", "slow_write", json.dumps({"city": "上海"})), _ctx())
    )
    assert write_result.error.code.value == "TIMEOUT"
    assert runtime.handler_calls["slow_write"] == 1


def test_high_risk_requires_approval():
    async def handler(params, ctx):
        return {"ok": True}

    class DummyOut(StrictModel):
        ok: bool

    tool = AgentTool(
        definition=ToolDefinition(
            name="cancel_order",
            description="取消订单",
            input_model=WeatherQueryInput,
            output_model=DummyOut,
            permission="weather:read",
            risk=RiskLevel.HIGH,
            timeout_s=2.0,
            idempotent=False,
        ),
        handler=handler,
    )
    registry = ToolRegistry()
    registry.register(tool)
    runtime = ToolRuntime(registry)
    rejected = _run(
        runtime.execute(ToolCall("c1", "cancel_order", json.dumps({"city": "上海"})), _ctx())
    )
    assert rejected.error.code.value == "APPROVAL_REQUIRED"
    assert runtime.handler_calls == {}

    approved = _run(
        runtime.execute(
            ToolCall("c2", "cancel_order", json.dumps({"city": "上海"})),
            build_context("tester", "viewer", "tr_approved", source="test", approvals=frozenset({"cancel_order"})),
        )
    )
    assert approved.ok is True
    assert runtime.handler_calls["cancel_order"] == 1
