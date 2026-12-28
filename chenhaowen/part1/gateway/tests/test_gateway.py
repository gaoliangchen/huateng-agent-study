"""网关最小集成测试：健康检查、模型路由与备用链、流式切换、用量统计。"""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from app.adapters import AdapterError, BaseAdapter, ChatResponse, StreamChunk, Usage
from app.config import ModelConfig, ProviderConfig, Settings
from app.main import app
from app.service import gateway as gateway_module
from app.service.gateway import Gateway
from app.service.router import Router
from app.service.usage import UsageMeter


class FakeAdapter(BaseAdapter):
    """可控的假上游：fail=True 时模拟持续不可用。"""

    name = "fake"
    default_base_url = "http://fake"

    def __init__(self, fail: bool = False, text: str = "回答") -> None:
        super().__init__()
        self.fail = fail
        self.text = text

    def payload(self, request):
        return {}

    def parse_response(self, data, request):
        return data

    async def complete(self, request):
        if self.fail:
            raise AdapterError(503, "upstream_unavailable", "上游不可用", retryable=True)
        return ChatResponse(content=self.text, usage=Usage(prompt_tokens=2, completion_tokens=1))

    async def stream(self, request):
        if self.fail:
            raise AdapterError(503, "upstream_unavailable", "上游不可用", retryable=True)
        yield StreamChunk(kind="content", data=self.text)
        yield StreamChunk(kind="finish", data="stop")
        yield StreamChunk(kind="usage", data=Usage(prompt_tokens=2, completion_tokens=1))


def make_settings() -> Settings:
    return Settings(
        providers={
            "primary": ProviderConfig(name="primary", adapter="ollama"),
            "backup": ProviderConfig(name="backup", adapter="ollama"),
        },
        models={
            "main": ModelConfig(name="main", provider="primary", model="m1"),
            "spare": ModelConfig(name="spare", provider="backup", model="m2"),
        },
        fallbacks={"main": ["spare"]},
        timeout=1.0,
    )


@pytest.fixture()
def client(monkeypatch):
    gateway = Gateway(make_settings())
    gateway.meter = UsageMeter()
    gateway._adapters["primary"] = FakeAdapter(fail=True)
    gateway._adapters["backup"] = FakeAdapter(text="备用回答")
    monkeypatch.setattr(gateway_module, "_gateway", gateway)
    with TestClient(app) as test_client:
        yield test_client


def sse_frames(text: str) -> list[dict]:
    return [json.loads(line[6:]) for line in text.splitlines() if line.startswith("data: ") and line[6:] != "[DONE]"]


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_router_candidates():
    router = Router(make_settings())
    assert [item.name for item in router.candidates("main")] == ["main", "spare"]
    assert [item.name for item in router.candidates("spare")] == ["spare"]


def test_stream_failover_to_backup_model(client):
    response = client.post(
        "/v1/chat/completions",
        json={"model": "main", "messages": [{"role": "user", "content": "hi"}]},
    )
    frames = sse_frames(response.text)
    assert response.status_code == 200
    assert "".join(f["choices"][0]["delta"].get("content", "") for f in frames if f["choices"]) == "备用回答"
    assert frames[-1]["usage"]["total_tokens"] == 3


def test_complete_failover_to_backup_model(client):
    response = client.post(
        "/v1/chat/completions",
        json={"model": "main", "stream": False, "messages": [{"role": "user", "content": "hi"}]},
    )
    assert response.status_code == 200
    assert response.json()["choices"][0]["message"]["content"] == "备用回答"


def test_unknown_model_returns_404(client):
    response = client.post(
        "/v1/chat/completions",
        json={"model": "missing", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "model_not_found"
