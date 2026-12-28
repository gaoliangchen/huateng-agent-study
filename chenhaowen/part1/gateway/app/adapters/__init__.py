"""厂商适配器注册表与统一入口。

用法：
    adapter = create_adapter("deepseek", api_key=key)
    result = await adapter.complete(request)

    async for chunk in adapter.stream(request):
        ...

新增厂商时只需实现 BaseAdapter 并用 register_adapter 登记。
"""

from __future__ import annotations

from typing import Any

from app.adapters.anthropic import AnthropicAdapter
from app.adapters.base import (
    AdapterError,
    BaseAdapter,
    ChatRequest,
    ChatResponse,
    StreamChunk,
    Usage,
)
from app.adapters.gemini import GeminiAdapter
from app.adapters.ollama import OllamaAdapter
from app.adapters.openai import OpenAIAdapter
from app.adapters.openai_compatible import (
    ArkAdapter,
    AzureOpenAIAdapter,
    DeepSeekAdapter,
    MoonshotAdapter,
    OpenAICompatibleAdapter,
    QwenAdapter,
    ZhipuAdapter,
)

_ADAPTERS: dict[str, type[BaseAdapter]] = {
    cls.name: cls
    for cls in (
        OpenAIAdapter,
        OpenAICompatibleAdapter,
        AzureOpenAIAdapter,
        AnthropicAdapter,
        GeminiAdapter,
        OllamaAdapter,
        DeepSeekAdapter,
        QwenAdapter,
        ZhipuAdapter,
        MoonshotAdapter,
        ArkAdapter,
    )
}

# 配置里常见的同义写法统一映射到规范名。
_ALIASES = {
    "openai_compatible": "openai-compatible",
    "dashscope": "qwen",
    "bailian": "qwen",
    "aliyun": "qwen",
    "google": "gemini",
    "claude": "anthropic",
    "azure": "azure_openai",
    "ark": "ark",
    "doubao": "ark",
    "local": "ollama",
    "vllm": "openai-compatible",
}

__all__ = [
    "AdapterError",
    "BaseAdapter",
    "ChatRequest",
    "ChatResponse",
    "StreamChunk",
    "Usage",
    "available_adapters",
    "create_adapter",
    "register_adapter",
]


def register_adapter(name: str, adapter_cls: type[BaseAdapter]) -> None:
    """登记（或覆盖）一个适配器，供配置按名字实例化。"""

    _ADAPTERS[name] = adapter_cls


def available_adapters() -> list[str]:
    return sorted(_ADAPTERS)


def create_adapter(provider: str, *, api_key: str = "", base_url: str | None = None, **kwargs: Any) -> BaseAdapter:
    """按厂商名创建适配器；base_url 为空时使用该适配器的默认地址。"""

    name = _ALIASES.get(provider, provider)
    adapter_cls = _ADAPTERS.get(name)
    if adapter_cls is None:
        raise AdapterError(400, "unsupported_provider", f"不支持的厂商: {provider}")
    return adapter_cls(api_key=api_key, base_url=base_url, **kwargs)
