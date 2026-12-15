import json

import httpx
import pytest
from fastapi.testclient import TestClient

from main import app


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("DASHSCOPE_API_KEY", "test-key")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    from chat import TaskStore
    app.state.tasks = TaskStore()
    return TestClient(app)


def test_models_include_three_providers_without_keys(client):
    response = client.get("/api/models")
    assert response.status_code == 200
    assert set(response.json()) == {"openai", "qwen", "deepseek"}
    assert all(response.json().values())
    assert "test-key" not in response.text


def test_create_validates_provider_model_prompt_and_key(client, monkeypatch):
    model = client.get("/api/models").json()["openai"][0]
    for body in [
        {"provider": "bad", "model": model, "prompt": "hi"},
        {"provider": "openai", "model": "not-a-model", "prompt": "hi"},
        {"provider": "openai", "model": model, "prompt": "  "},
    ]:
        assert client.post("/api/questions", json=body).status_code == 400
    monkeypatch.delenv("OPENAI_API_KEY")
    assert client.post("/api/questions", json={"provider": "openai", "model": model, "prompt": "hi"}).status_code == 503


def test_task_expires_and_is_single_use():
    from chat import TaskStore

    now = [100.0]
    store = TaskStore(ttl=10, clock=lambda: now[0])
    task_id = store.create("openai", "gpt-4o-mini", "hi")
    assert store.consume(task_id) == ("openai", "gpt-4o-mini", "hi")
    assert store.consume(task_id) is None
    task_id = store.create("openai", "gpt-4o-mini", "hi")
    now[0] = 111.0
    assert store.consume(task_id) is None


def test_sse_streams_delta_usage_and_done(client, monkeypatch):
    from chat import stream_completion

    async def fake_stream(provider, model, prompt):
        assert (provider, model, prompt) == ("openai", "gpt-4o-mini", "hello")
        yield "delta", "你"
        yield "delta", "好"
        yield "usage", {"input_tokens": 3, "output_tokens": 2, "total_tokens": 5}

    monkeypatch.setattr("main.stream_completion", fake_stream)
    response = client.post("/api/questions", json={"provider": "openai", "model": "gpt-4o-mini", "prompt": "hello"})
    assert response.status_code == 200
    task_id = response.json()["id"]
    result = client.get(f"/api/questions/{task_id}/stream")
    assert result.status_code == 200
    assert result.headers["content-type"].startswith("text/event-stream")
    assert "".join(result.text.splitlines(keepends=True)) == (
        'event: delta\ndata: "你"\n\n'
        'event: delta\ndata: "好"\n\n'
        'event: usage\ndata: {"input_tokens":3,"output_tokens":2,"total_tokens":5}\n\n'
        'event: done\ndata: {}\n\n'
    )
    assert client.get(f"/api/questions/{task_id}/stream").status_code == 404


def test_stream_error_and_missing_usage(client, monkeypatch):
    async def broken(*args):
        yield "delta", "partial"
        raise httpx.TimeoutException("secret upstream info")

    monkeypatch.setattr("main.stream_completion", broken)
    model = client.get('/api/models').json()['deepseek'][0]
    task = client.post("/api/questions", json={"provider": "deepseek", "model": model, "prompt": "hi"}).json()["id"]
    result = client.get(f"/api/questions/{task}/stream")
    assert 'event: delta\ndata: "partial"' in result.text
    assert 'event: error\ndata: "上游服务超时，请稍后重试"' in result.text
    assert "secret upstream info" not in result.text
    assert "event: done" not in result.text

    async def no_usage(*args):
        yield "delta", "ok"

    monkeypatch.setattr("main.stream_completion", no_usage)
    task = client.post("/api/questions", json={"provider": "deepseek", "model": model, "prompt": "hi"}).json()["id"]
    result = client.get(f"/api/questions/{task}/stream")
    assert "event: usage" not in result.text
    assert "event: done" in result.text


def test_quota_error_is_not_misreported_as_auth_error(client, monkeypatch):
    async def quota_error(*args):
        response = httpx.Response(403, json={'error': {'code': 'insufficient_quota'}}, request=httpx.Request('POST', 'https://example.com'))
        raise httpx.HTTPStatusError('forbidden', request=response.request, response=response)
        yield 'delta', 'unreachable'

    monkeypatch.setattr('main.stream_completion', quota_error)
    task = client.post('/api/questions', json={'provider': 'qwen', 'model': client.get('/api/models').json()['qwen'][0], 'prompt': 'hi'}).json()['id']
    result = client.get(f'/api/questions/{task}/stream')
    assert '余额或额度不足' in result.text
    assert '认证失败' not in result.text


def test_free_tier_quota_error_is_not_misreported_as_auth_error(client, monkeypatch):
    async def free_tier_error(*args):
        response = httpx.Response(403, json={'error': {'code': 'AllocationQuota.FreeTierOnly'}}, request=httpx.Request('POST', 'https://example.com'))
        raise httpx.HTTPStatusError('forbidden', request=response.request, response=response)
        yield 'delta', 'unreachable'

    monkeypatch.setattr('main.stream_completion', free_tier_error)
    task = client.post('/api/questions', json={'provider': 'qwen', 'model': client.get('/api/models').json()['qwen'][0], 'prompt': 'hi'}).json()['id']
    result = client.get(f'/api/questions/{task}/stream')
    assert '免费额度' in result.text
    assert '认证失败' not in result.text


def test_upstream_adapter_parses_openai_chunks_and_usage(monkeypatch):
    from chat import stream_completion

    captured = {}

    class FakeResponse:
        status_code = 200
        is_error = False

        def raise_for_status(self):
            pass

        async def aiter_lines(self):
            for payload in [
                {"choices": [{"delta": {"content": "hi"}}]},
                {"choices": [], "usage": {"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6}},
            ]:
                yield "data: " + json.dumps(payload)
            yield "data: [DONE]"

    class FakeStream:
        async def __aenter__(self):
            return FakeResponse()

        async def __aexit__(self, *args):
            pass

    class FakeClient:
        def __init__(self, **kwargs):
            pass

        def stream(self, method, url, **kwargs):
            captured.update({"method": method, "url": url, **kwargs})
            return FakeStream()

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

    monkeypatch.setattr("chat.httpx.AsyncClient", FakeClient)
    monkeypatch.setenv("DASHSCOPE_API_KEY", "test-key")

    async def collect():
        return [item async for item in stream_completion("qwen", "qwen-plus", "hello")]

    import asyncio
    assert asyncio.run(collect()) == [
        ("delta", "hi"),
        ("usage", {"input_tokens": 4, "output_tokens": 2, "total_tokens": 6}),
    ]
    assert captured["json"]["stream_options"] == {"include_usage": True}
    assert captured["headers"]["Authorization"] == "Bearer test-key"
    assert "dashscope" in captured["url"]


def test_adapter_rejects_malformed_upstream_chunk(monkeypatch):
    from chat import UpstreamError, stream_completion

    class FakeResponse:
        is_error = False

        def raise_for_status(self):
            pass

        async def aiter_lines(self):
            yield 'data: [1, 2]'

    class FakeStream:
        async def __aenter__(self):
            return FakeResponse()

        async def __aexit__(self, *args):
            pass

    class FakeClient:
        def __init__(self, **kwargs):
            pass

        def stream(self, *args, **kwargs):
            return FakeStream()

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

    monkeypatch.setattr('chat.httpx.AsyncClient', FakeClient)
    monkeypatch.setenv('OPENAI_API_KEY', 'test-key')

    async def collect():
        return [event async for event in stream_completion('openai', 'gpt-4o-mini', 'hi')]

    import asyncio
    with pytest.raises(UpstreamError):
        asyncio.run(collect())


def test_deepseek_uses_chat_completions_endpoint():
    from chat import PROVIDERS
    assert PROVIDERS['deepseek'].url == 'https://api.deepseek.com/chat/completions'


def test_http_client_supports_socks_proxy(monkeypatch):
    monkeypatch.setenv('ALL_PROXY', 'socks5://127.0.0.1:1080')
    monkeypatch.delenv('HTTP_PROXY', raising=False)
    monkeypatch.delenv('HTTPS_PROXY', raising=False)
    import asyncio
    proxy_client = httpx.AsyncClient()
    asyncio.run(proxy_client.aclose())


def test_page_contains_eventsource_and_usage(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "EventSource" in response.text
    assert "input_tokens" in response.text
    assert "output_tokens" in response.text
    assert "total_tokens" in response.text
    assert "textContent" in response.text
