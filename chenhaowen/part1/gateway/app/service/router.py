"""模型路由：按对外模型名给出候选顺序（主模型 + 备用链）。"""

from __future__ import annotations

from app.adapters import AdapterError
from app.config import ModelConfig, Settings


class Router:
    """只负责"选哪个模型"，不关心具体厂商协议；备用链来自配置。"""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def candidates(self, model: str) -> list[ModelConfig]:
        """返回该模型的首选与备用模型；未登记时抛 404。"""

        primary = self.settings.models.get(model)
        if primary is None:
            raise AdapterError(404, "model_not_found", f"未登记的模型: {model}")
        result = [primary]
        seen = {primary.name}
        for name in self.settings.fallbacks.get(model, []):
            target = self.settings.models.get(name)
            if target is not None and name not in seen:
                result.append(target)
                seen.add(name)
        return result

    def provider_of(self, model: str) -> str:
        return self.candidates(model)[0].provider
