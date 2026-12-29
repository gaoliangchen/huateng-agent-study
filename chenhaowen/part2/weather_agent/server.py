"""FastAPI 服务：可视化页面 + 确定性工具调用 + 真实 Function Calling。"""

from __future__ import annotations

import json
import uuid
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from fastapi import Body, FastAPI, Header, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse

from .agent_loop import AgentLoop, LLMNotConfigured, LLMSettings
from .contracts import ToolCall, build_context
from .runtime import AuditLog, ToolRegistry, ToolRuntime, TraceStore
from .weather_tool import WEATHER_TOOL

WEB_DIR = Path(__file__).resolve().parent.parent / "web"


def create_app() -> FastAPI:
    registry = ToolRegistry()
    registry.register(WEATHER_TOOL)

    traces = TraceStore()
    audit = AuditLog()
    runtime = ToolRuntime(registry, audit=audit, traces=traces)
    settings = LLMSettings.from_env()
    loop = AgentLoop(runtime, registry, settings)

    app = FastAPI(title="Weather Tool Runtime", version="1.0.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.runtime = runtime
    app.state.registry = registry
    app.state.traces = traces
    app.state.audit = audit
    app.state.loop = loop
    app.state.settings = settings

    @app.exception_handler(Exception)
    async def unhandled(_request, exc: Exception) -> JSONResponse:
        return JSONResponse(
            {"error": {"code": "INTERNAL_ERROR", "message": f"{type(exc).__name__}: {exc}"}},
            status_code=500,
        )

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(WEB_DIR / "index.html")

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "tools": registry.names(),
            "data_source": _data_source_mode(),
            "llm_configured": settings.configured,
        }

    @app.get("/api/config")
    async def config() -> dict[str, Any]:
        return {
            "llm": {
                "configured": settings.configured,
                "backend": settings.backend,
                "model": settings.model,
                "base_url": settings.base_url,
            },
            "data_source": _data_source_mode(),
            "tools": registry.names(),
        }

    @app.get("/api/tools")
    async def tools() -> dict[str, Any]:
        return {
            "tools": [
                {
                    "definition": tool.definition.to_public_dict(),
                    "model_tool": tool.definition.to_model_tool(),
                }
                for tool in registry.list_tools()
            ]
        }

    @app.post("/api/weather")
    async def weather(
        payload: dict[str, Any] = Body(...),
        x_user: str = Header(default="web-guest"),
        x_role: str = Header(default="viewer"),
    ) -> JSONResponse:
        trace_id = _new_trace_id()
        ctx = build_context(x_user, x_role, trace_id, source="web")
        call = ToolCall(
            id=f"call_{uuid.uuid4().hex[:10]}",
            name="get_weather",
            arguments=json.dumps(payload, ensure_ascii=False),
        )
        before = runtime.handler_calls.get("get_weather", 0)
        result = await runtime.execute(call, ctx)
        after = runtime.handler_calls.get("get_weather", 0)
        body = {
            "trace_id": trace_id,
            "tool_call_id": call.id,
            "ok": result.ok,
            "error": result.error.model_dump() if result.error else None,
            "result": None if not result.ok else json.loads(result.content),
            "duration_ms": result.duration_ms,
            "trace": traces.get(trace_id),
            "audit": audit.recent(5),
            "handler_calls": after - before,
        }
        return JSONResponse(body, status_code=200 if result.ok else 422)

    @app.post("/api/chat")
    async def chat(payload: dict[str, Any] = Body(...)):
        message = str(payload.get("message") or "").strip()
        if not message:
            raise HTTPException(status_code=400, detail="message 不能为空")
        trace_id = _new_trace_id()
        stream_mode = bool(payload.get("stream", True))
        ctx = build_context(
            str(payload.get("user_id") or "web-guest"),
            str(payload.get("role") or "viewer"),
            trace_id,
            source="model",
        )

        if stream_mode:
            async def events() -> AsyncIterator[str]:
                """SSE：模型增量边收边发；工具执行完成后再下发 tool_call 事件。"""
                try:
                    async for event in loop.stream(message, ctx):
                        if event["type"] == "final":
                            event["trace"] = traces.get(trace_id)
                            event["audit"] = audit.recent(10)
                        yield _sse(event)
                except LLMNotConfigured as exc:
                    yield _sse(
                        {"type": "error", "code": "LLM_NOT_CONFIGURED", "message": str(exc)}
                    )
                except Exception as exc:  # noqa: BLE001 - 流已开始，只能发错误事件
                    yield _sse(
                        {
                            "type": "error",
                            "code": "LLM_REQUEST_FAILED",
                            "message": f"{type(exc).__name__}: {exc}",
                        }
                    )
                yield "data: [DONE]\n\n"

            return StreamingResponse(
                events(),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )

        try:
            run = await loop.run(message, ctx)
        except LLMNotConfigured as exc:
            return JSONResponse(
                {
                    "error": {"code": "LLM_NOT_CONFIGURED", "message": str(exc)},
                    "hint": "在 .env 中配置 LLM_API_KEY / LLM_BASE_URL / LLM_MODEL 后重启服务；"
                    "页面上的「直接调用工具」不依赖模型。",
                },
                status_code=503,
            )
        except RuntimeError as exc:
            return JSONResponse(
                {"error": {"code": "LLM_REQUEST_FAILED", "message": str(exc)}},
                status_code=502,
            )
        body = run.to_dict()
        body["trace"] = traces.get(trace_id)
        body["audit"] = audit.recent(10)
        return JSONResponse(body)

    @app.get("/api/audit")
    async def audit_log(limit: int = Query(default=30, ge=1, le=200)) -> dict[str, Any]:
        return {"records": audit.recent(limit)}

    @app.get("/api/traces")
    async def recent_traces(limit: int = Query(default=10, ge=1, le=100)) -> dict[str, Any]:
        return {"traces": traces.recent(limit)}

    @app.get("/api/trace/{trace_id}")
    async def get_trace(trace_id: str) -> dict[str, Any]:
        trace = traces.get(trace_id)
        if trace is None:
            raise HTTPException(status_code=404, detail="trace 不存在")
        return trace

    return app


def _data_source_mode() -> str:
    import os

    return os.getenv("WEATHER_SOURCE", "auto")


def _sse(payload: dict[str, Any]) -> str:
    """一条 SSE 帧；ensure_ascii=False 让中文原样下发。"""
    return "data: " + json.dumps(payload, ensure_ascii=False) + "\n\n"


def _new_trace_id() -> str:
    return f"tr_{uuid.uuid4().hex[:12]}"


app = create_app()
