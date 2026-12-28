"""OpenAI 兼容协议的国内厂商适配器。

这些厂商的请求/响应结构与 OpenAI 一致，因此只覆盖默认地址（个别再补请求头），
复用 OpenAIAdapter 的完整收发与解析逻辑。
"""

from __future__ import annotations

from app.adapters.openai import OpenAIAdapter


class OpenAICompatibleAdapter(OpenAIAdapter):
    """自建或三方 OpenAI 兼容服务（vLLM、OpenRouter 等）的通用适配器。"""

    name = "openai-compatible"
    default_base_url = "http://localhost:8000/v1"


class DeepSeekAdapter(OpenAICompatibleAdapter):
    """DeepSeek 官方接口；流式 delta 中可能带 reasoning_content。"""

    name = "deepseek"
    default_base_url = "https://api.deepseek.com/v1"
    # 只支持 JSON 模式，不接受带 schema 的严格模式。
    json_schema_supported = False
    # 不接受 stream_options，用量由末块自带或干脆不返回。
    stream_usage_supported = False


class QwenAdapter(OpenAICompatibleAdapter):
    """阿里云百炼（DashScope）的 OpenAI 兼容模式。"""

    name = "qwen"
    default_base_url = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    json_schema_supported = False
    stream_usage_supported = False


class ZhipuAdapter(OpenAICompatibleAdapter):
    """智谱 GLM 开放平台。"""

    name = "zhipu"
    default_base_url = "https://open.bigmodel.cn/api/paas/v4"
    json_schema_supported = False
    stream_usage_supported = False


class MoonshotAdapter(OpenAICompatibleAdapter):
    """月之暗面 Kimi 开放平台。"""

    name = "moonshot"
    default_base_url = "https://api.moonshot.cn/v1"
    json_schema_supported = False
    stream_usage_supported = False


class ArkAdapter(OpenAICompatibleAdapter):
    """火山引擎方舟（豆包）模型服务。"""

    name = "ark"
    default_base_url = "https://ark.cn-beijing.volces.com/api/v3"
    json_schema_supported = False
    stream_usage_supported = False


class AzureOpenAIAdapter(OpenAICompatibleAdapter):
    """Azure OpenAI：模型名放在路径里，鉴权用 api-key 头而不是 Bearer。"""

    name = "azure_openai"
    default_base_url = "https://example.openai.azure.com"

    def __init__(self, api_key: str = "", base_url: str | None = None, *, api_version: str = "2024-10-21", **kwargs) -> None:
        super().__init__(api_key, base_url, **kwargs)
        self.api_version = api_version

    def url(self, request, stream: bool) -> str:
        return f"{self.base_url}/openai/deployments/{request.model}/chat/completions?api-version={self.api_version}"

    def headers(self) -> dict[str, str]:
        return {"api-key": self.api_key}
