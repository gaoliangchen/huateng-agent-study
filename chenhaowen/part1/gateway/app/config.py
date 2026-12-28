"""配置加载：优先读 gateway.yaml，缺失时回退 gateway.example.yaml。"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict

PROJECT_DIR = Path(__file__).resolve().parent.parent
CONFIG_FILES = ("gateway.yaml", "gateway.example.yaml")
_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


class ProviderConfig(BaseModel):
    """一个上游厂商；adapter 决定使用哪个协议实现。"""

    model_config = ConfigDict(frozen=True)

    name: str
    adapter: str
    api_key: str = ""
    base_url: str | None = None
    api_version: str | None = None


class ModelConfig(BaseModel):
    """对外模型名到上游真实模型 ID 的映射。"""

    model_config = ConfigDict(frozen=True)

    name: str
    provider: str
    model: str


class Settings(BaseModel):
    """整份网关配置；字段类型由 Pydantic 在加载时校验。"""

    model_config = ConfigDict(frozen=True)

    providers: dict[str, ProviderConfig]
    models: dict[str, ModelConfig]
    # 备用链：模型名 -> 备用模型名列表，主模型不可用时按序切换。
    fallbacks: dict[str, list[str]] = {}
    timeout: float = 60.0
    max_steps: int = 6


def expand_env(value: Any) -> Any:
    """把 ${ENV_VAR} 替换成环境变量；未设置时替换为空串。"""

    if isinstance(value, str):
        return _ENV_PATTERN.sub(lambda match: os.environ.get(match.group(1), ""), value)
    if isinstance(value, dict):
        return {key: expand_env(item) for key, item in value.items()}
    if isinstance(value, list):
        return [expand_env(item) for item in value]
    return value


def load_settings(path: str | Path | None = None) -> Settings:
    """读取并解析配置；配置文件里的敏感信息通过环境变量注入。"""

    if path is None:
        for name in CONFIG_FILES:
            candidate = PROJECT_DIR / name
            if candidate.exists():
                path = candidate
                break
        if path is None:
            raise FileNotFoundError(f"在 {PROJECT_DIR} 下找不到 {' / '.join(CONFIG_FILES)}")

    data = expand_env(yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {})
    providers = {
        name: ProviderConfig(
            name=name,
            adapter=raw.get("adapter") or name,
            api_key=raw.get("api_key") or "",
            base_url=raw.get("base_url") or None,
            api_version=raw.get("api_version") or None,
        )
        for name, raw in (data.get("providers") or {}).items()
    }
    models = {
        item["name"]: ModelConfig(name=item["name"], provider=item["provider"], model=item["model"])
        for item in data.get("models") or ()
    }
    return Settings(
        providers=providers,
        models=models,
        fallbacks={name: list(chain) for name, chain in (data.get("fallbacks") or {}).items()},
        timeout=data.get("timeout") or 60.0,
        max_steps=data.get("max_steps") or 6,
    )
