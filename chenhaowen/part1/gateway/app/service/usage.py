"""按模型累计 Token 用量，供 Agent 循环与网关统计。"""

from __future__ import annotations

from pydantic import BaseModel

from app.adapters import Usage


class ModelUsage(BaseModel):
    """单个模型的累计用量。"""

    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    requests: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class UsageMeter:
    """进程内按模型累加用量；asyncio 单线程执行，无需加锁。"""

    def __init__(self) -> None:
        self._usage: dict[str, ModelUsage] = {}

    def add(self, model: str, usage: Usage) -> ModelUsage:
        """累加一次调用的用量，并返回该模型的最新累计值。"""

        record = self._usage.setdefault(model, ModelUsage(model=model))
        record.prompt_tokens += usage.prompt_tokens
        record.completion_tokens += usage.completion_tokens
        record.requests += 1
        return record

    def get(self, model: str) -> ModelUsage | None:
        return self._usage.get(model)

    def total_tokens(self, model: str) -> int:
        record = self._usage.get(model)
        return record.total_tokens if record else 0

    def snapshot(self) -> dict[str, ModelUsage]:
        return dict(self._usage)

    def reset(self, model: str | None = None) -> None:
        """清空统计；传入模型名时只重置该模型。"""

        if model is None:
            self._usage.clear()
        else:
            self._usage.pop(model, None)


# 进程级默认统计器：多个 AgentLoop 实例按模型共享累计值。
usage_meter = UsageMeter()
