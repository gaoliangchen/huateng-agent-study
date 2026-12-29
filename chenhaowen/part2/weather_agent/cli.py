"""命令行入口：绕开模型，对 Tool Runtime 做确定性验收。

用法：
  python -m weather_agent.cli tools
  python -m weather_agent.cli call 上海 --days 4
  python -m weather_agent.cli guard            # 演示非法调用在 handler 之前被拒绝
  python -m weather_agent.cli chat "杭州明天要带伞吗"
  python -m weather_agent.cli serve --port 8022
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import uuid

from .agent_loop import AgentLoop, LLMNotConfigured, LLMSettings
from .contracts import ToolCall, build_context
from .runtime import AuditLog, ToolRegistry, ToolRuntime, TraceStore
from .weather_tool import WEATHER_TOOL


def build_stack() -> tuple[ToolRegistry, ToolRuntime, TraceStore, AgentLoop]:
    registry = ToolRegistry()
    registry.register(WEATHER_TOOL)
    traces = TraceStore()
    audit = AuditLog()
    runtime = ToolRuntime(registry, audit=audit, traces=traces)
    return registry, runtime, traces, AgentLoop(runtime, registry, LLMSettings.from_env())


def _ctx(role: str, trace_id: str):
    return build_context("cli-user", role, trace_id, source="cli")


def cmd_tools(_: argparse.Namespace) -> int:
    registry, _, _, _ = build_stack()
    tool = WEATHER_TOOL.definition
    print("=" * 72)
    print(f"工具：{tool.name}")
    print(f"描述：{tool.description}")
    print(f"权限：{tool.permission}    风险：{tool.risk.value}    超时：{tool.timeout_s}s    "
          f"幂等：{tool.idempotent}    最大尝试：{tool.max_attempts}")
    print("-" * 72)
    print("Input Schema：")
    print(json.dumps(tool.input_model.model_json_schema(), ensure_ascii=False, indent=2))
    print("-" * 72)
    print("模型实际收到的 JSON（不含 handler / 权限 / 内部依赖）：")
    print(json.dumps(tool.to_model_tool(), ensure_ascii=False, indent=2))
    print("=" * 72)
    assert registry.names() == [tool.name]
    return 0


def cmd_call(args: argparse.Namespace) -> int:
    _, runtime, traces, _ = build_stack()
    trace_id = f"tr_cli_{uuid.uuid4().hex[:8]}"
    call = ToolCall(
        id=f"call_{uuid.uuid4().hex[:8]}",
        name="get_weather",
        arguments=json.dumps(
            {"city": args.city, "days": args.days, "unit": args.unit}, ensure_ascii=False
        ),
    )
    result = asyncio.run(runtime.execute(call, _ctx(args.role, trace_id)))
    payload = json.loads(result.content)

    if args.json:
        print(json.dumps(
            {"tool_call_id": result.tool_call_id, "ok": result.ok, "content": payload,
             "trace": traces.get(trace_id)},
            ensure_ascii=False, indent=2,
        ))
        return 0 if result.ok else 1

    print(f"trace_id     : {trace_id}")
    print(f"tool_call_id : {result.tool_call_id}")
    if not result.ok:
        print(f"结果         : 被拒绝 / 失败  {payload['error']['code']}")
        print(f"原因         : {payload['error']['message']}")
        print(f"hint         : {payload['error'].get('hint')}")
        _print_trace(traces, trace_id)
        return 1

    current = payload["current"]
    print(f"结果         : 成功（{result.duration_ms} ms，数据源 {payload['source']}）")
    print("-" * 72)
    print(f"{payload['city']} {payload['region']} {payload['country']}  时区 {payload['timezone']}")
    print(f"当前：{current['condition']}  {current['temperature']}°  "
          f"体感 {current['feels_like']}°  湿度 {current['humidity']}%  "
          f"风速 {current['wind_speed']} km/h  降水概率 {current['precipitation_probability']}%")
    print(f"观测时间：{current['observed_at']}")
    print("-" * 72)
    print("未来 24 小时：")
    for point in payload["hourly"][:8]:
        print(f"  {point['time'][-11:]}  {point['temperature']:>6}°  "
              f"{point['condition']:<6} 降水 {point['precipitation_probability']}%")
    print("-" * 72)
    print("逐日预报：")
    for day in payload["daily"]:
        print(f"  {day['date']}  {day['temp_min']:>5}° ~ {day['temp_max']:<5}°  "
              f"{day['condition']:<6} 降水 {day['precipitation_probability']}%")
    _print_trace(traces, trace_id)
    return 0


def cmd_guard(_: argparse.Namespace) -> int:
    """四个非法调用场景：Runtime 必须在 handler 之前拒绝。"""
    _, runtime, traces, _ = build_stack()
    scenarios = [
        (
            "模型偷偷塞入身份字段",
            "viewer",
            {"city": "上海", "days": 3, "user_id": "admin"},
        ),
        (
            "参数类型错误（字符串冒充数字）",
            "viewer",
            {"city": "上海", "days": "3"},
        ),
        (
            "缺少权限的访客",
            "guest",
            {"city": "上海", "days": 3},
        ),
        (
            "参数范围越界",
            "viewer",
            {"city": "上海", "days": 30},
        ),
    ]
    baseline = runtime.handler_calls.get("get_weather", 0)
    print("=" * 72)
    print("确定性验收：非法调用不允许进入 handler")
    print("=" * 72)
    failures = 0
    for index, (label, role, payload) in enumerate(scenarios, start=1):
        trace_id = f"tr_guard_{index}_{uuid.uuid4().hex[:6]}"
        call = ToolCall(
            id=f"call_guard_{index}",
            name="get_weather",
            arguments=json.dumps(payload, ensure_ascii=False),
        )
        before = runtime.handler_calls.get("get_weather", 0)
        result = asyncio.run(runtime.execute(call, _ctx(role, trace_id)))
        after = runtime.handler_calls.get("get_weather", 0)
        body = json.loads(result.content)
        blocked = (not result.ok) and after == before
        failures += 0 if blocked else 1
        print(f"[{index}] {label}")
        print(f"    role={role}  args={json.dumps(payload, ensure_ascii=False)}")
        print(f"    -> {'已拦截' if blocked else '未拦截'} "
              f"code={body.get('error', {}).get('code')}  handler 调用次数 +{after - before}")
        print(f"    tool_call_id 保持为 {result.tool_call_id}")
    final = runtime.handler_calls.get("get_weather", 0)
    print("-" * 72)
    print(f"handler 总调用次数：{final - baseline}（期望 0）  拒绝总数：{runtime.rejected}")
    print("=" * 72)
    return 0 if failures == 0 and final == baseline else 1


def cmd_chat(args: argparse.Namespace) -> int:
    _, runtime, traces, loop = build_stack()
    trace_id = f"tr_chat_{uuid.uuid4().hex[:8]}"
    if not loop.settings.configured:
        print("未配置模型凭据（LLM_API_KEY）。可以用 `call` 子命令做确定性验收。")
        print("网关模式：先启动 part1 gateway 并设置 LLM_MODEL=qwen3-local")
        print("直连模式：export LLM_BACKEND=direct LLM_API_KEY=sk-xxx")
        return 2

    async def consume() -> None:
        async for event in loop.stream(args.message, _ctx(args.role, trace_id)):
            kind = event["type"]
            if kind == "delta":
                print(event["text"], end="", flush=True)
            elif kind == "tool_call":
                print(
                    f"\n  [tool_call] {event['tool_call_id']} {event['name']} "
                    f"ok={event['ok']} {event['duration_ms']}ms",
                    flush=True,
                )
            elif kind == "error":
                print(f"\n模型错误 {event['code']}：{event['message']}")
            elif kind == "final":
                print()
                print(
                    f"（{event['turns']} 轮 · {event['usage'].get('total_tokens', 0)} tokens · "
                    f"trace {event['trace_id']}）"
                )

    try:
        asyncio.run(consume())
    except LLMNotConfigured as exc:
        print(f"模型未配置：{exc}")
        return 2
    _print_trace(traces, trace_id)
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    os.environ.setdefault("WEATHER_SOURCE", args.source)
    print(f"可视化页面：http://127.0.0.1:{args.port}/")
    uvicorn.run("weather_agent.server:app", host=args.host, port=args.port, reload=args.reload)
    return 0


def _print_trace(traces: TraceStore, trace_id: str) -> None:
    trace = traces.get(trace_id)
    if not trace:
        return
    print("-" * 72)
    print("Trace：")
    for event in trace["events"]:
        duration = f"{event['duration_ms']}ms" if event["duration_ms"] is not None else ""
        print(f"  {event['seq']:>2}. [{event['status']:<5}] {event['stage']:<16} "
              f"{event['detail']} {duration}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="weather_agent", description="天气工具与 Tool Runtime 验收 CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("tools", help="打印工具契约与模型可见 JSON").set_defaults(func=cmd_tools)

    call_parser = sub.add_parser("call", help="绕开模型直接执行一次工具调用")
    call_parser.add_argument("city")
    call_parser.add_argument("--days", type=int, default=3)
    call_parser.add_argument("--unit", choices=["celsius", "fahrenheit"], default="celsius")
    call_parser.add_argument("--role", default="viewer", choices=["viewer", "admin", "guest"])
    call_parser.add_argument("--json", action="store_true")
    call_parser.set_defaults(func=cmd_call)

    sub.add_parser("guard", help="演示非法调用在 handler 之前被拒绝").set_defaults(func=cmd_guard)

    chat_parser = sub.add_parser("chat", help="通过模型完成一次真实 Function Calling")
    chat_parser.add_argument("message")
    chat_parser.add_argument("--role", default="viewer", choices=["viewer", "admin", "guest"])
    chat_parser.set_defaults(func=cmd_chat)

    serve_parser = sub.add_parser("serve", help="启动可视化页面与 API")
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=8022)
    serve_parser.add_argument("--source", choices=["auto", "live", "fixture"], default="auto")
    serve_parser.add_argument("--reload", action="store_true")
    serve_parser.set_defaults(func=cmd_serve)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
