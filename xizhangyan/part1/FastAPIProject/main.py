"""Single-turn multi-provider chat and EventSource endpoints."""

import json
import os
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from chat import PROVIDERS, TaskStore, UpstreamError, stream_completion

app = FastAPI()
app.state.tasks = TaskStore()


class Question(BaseModel):
    provider: str
    model: str
    prompt: str


def sse(event: str, data: object) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False, separators=(',', ':'))}\n\n"


@app.get("/")
async def home():
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.get("/api/models")
async def models():
    return {name: config.models for name, config in PROVIDERS.items()}


@app.post("/api/questions")
async def create_question(question: Question, request: Request):
    config = PROVIDERS.get(question.provider)
    if config is None or question.model not in config.models or not question.prompt.strip():
        raise HTTPException(400, "无效的服务商、模型或问题")
    if not os.getenv(config.key_name):
        raise HTTPException(503, f"未配置 {config.key_name}")
    task_id = request.app.state.tasks.create(question.provider, question.model, question.prompt.strip())
    return {"id": task_id}


@app.get("/api/questions/{task_id}/stream")
async def question_stream(task_id: str, request: Request):
    task = request.app.state.tasks.consume(task_id)
    if task is None:
        raise HTTPException(404, "任务不存在、已过期或已被使用")

    async def events():
        try:
            async for event, data in stream_completion(*task):
                if await request.is_disconnected():
                    return
                yield sse(event, data)
            if not await request.is_disconnected():
                yield sse("done", {})
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            try:
                error = exc.response.json().get("error", {})
                code = error.get("code") if isinstance(error, dict) else None
            except (ValueError, httpx.ResponseNotRead, AttributeError):
                code = None
            if code == "insufficient_quota":
                message = "服务商账户余额或额度不足，请检查账户额度"
            elif code == "AllocationQuota.FreeTierOnly":
                message = "当前账户仅可使用免费额度；请检查该模型的免费额度或开通付费调用"
            elif status in (401, 403):
                message = "上游认证失败，请检查 API Key 或账户权限"
            elif status == 429:
                message = "上游请求过于频繁，请稍后重试"
            else:
                message = "上游服务返回错误，请稍后重试"
            yield sse("error", message)
        except httpx.TimeoutException:
            yield sse("error", "上游服务超时，请稍后重试")
        except (httpx.RequestError, UpstreamError):
            yield sse("error", "上游服务连接或响应异常，请稍后重试")

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"},
    )
