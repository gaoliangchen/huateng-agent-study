"""模型响应失败时的降级：回退到同一问题近期成功生成的只读答案。

安全使用缓存答案需要同时满足：
1. 任务键一致（同一问题）；
2. 协议版本一致（输出结构未变）；
3. 仍在有效期内。
任一不满足则 decision = None，由调用方走既有的兜底逻辑。
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Iterable
from typing import Any

from pydantic import BaseModel, ConfigDict

# 当前答案协议版本；输出结构变更时应递增，旧缓存随之失效。
PROTOCOL_VERSION = 1
DEFAULT_TTL_SECONDS = 300.0
DEFAULT_MAX_ENTRIES = 256


class CachedAnswer(BaseModel):
    """只读的缓存答案；模型不可用时直接回放。"""

    model_config = ConfigDict(frozen=True)

    task_key: str
    protocol_version: int
    answer: str
    model: str = ""
    created_at: float
    expires_at: float

    def is_expired(self, now: float) -> bool:
        return now >= self.expires_at


class FallbackDecision(BaseModel):
    """降级决策；decision 为 None 表示没有可安全使用的结果。"""

    model_config = ConfigDict(frozen=True)

    decision: CachedAnswer | None = None
    reason: str = ""


def task_key(messages: Iterable[dict[str, Any]]) -> str:
    """把问题（消息序列）归一化后取哈希，作为任务键。"""

    canonical = json.dumps(list(messages), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class AnswerCache:
    """进程内的答案缓存；按任务键保存并校验协议版本与有效期。"""

    def __init__(self, ttl: float = DEFAULT_TTL_SECONDS, max_entries: int = DEFAULT_MAX_ENTRIES) -> None:
        self.ttl = ttl
        self.max_entries = max_entries
        self._entries: dict[str, CachedAnswer] = {}

    def put(
        self,
        key: str,
        answer: str,
        *,
        model: str = "",
        protocol_version: int = PROTOCOL_VERSION,
        now: float | None = None,
    ) -> CachedAnswer:
        """记录一次成功生成的答案，供后续降级回放。"""

        current = time.time() if now is None else now
        cached = CachedAnswer(
            task_key=key,
            protocol_version=protocol_version,
            answer=answer,
            model=model,
            created_at=current,
            expires_at=current + self.ttl,
        )
        self._entries[key] = cached
        self._prune(current)
        return cached

    def decide(
        self,
        key: str,
        *,
        protocol_version: int = PROTOCOL_VERSION,
        now: float | None = None,
    ) -> FallbackDecision:
        """依次检查任务键、协议版本、有效期，返回可安全回放的答案。"""

        current = time.time() if now is None else now
        cached = self._entries.get(key)
        if cached is None:
            return FallbackDecision(reason="未命中任务键")
        if cached.protocol_version != protocol_version:
            return FallbackDecision(
                reason=f"协议版本不一致：缓存 {cached.protocol_version}，当前 {protocol_version}"
            )
        if cached.is_expired(current):
            self._entries.pop(key, None)
            return FallbackDecision(reason="缓存答案已过期")
        return FallbackDecision(decision=cached, reason="命中近期成功答案")

    def clear(self) -> None:
        self._entries.clear()

    def _prune(self, now: float) -> None:
        """清理过期条目，并在超出容量时淘汰最早写入的答案。"""

        for key in [key for key, cached in self._entries.items() if cached.is_expired(now)]:
            self._entries.pop(key, None)
        if len(self._entries) > self.max_entries:
            for key in sorted(self._entries, key=lambda item: self._entries[item].created_at)[
                : len(self._entries) - self.max_entries
            ]:
                self._entries.pop(key, None)


# 进程级默认缓存：多个 AgentLoop 实例共享同一批成功答案。
answer_cache = AnswerCache()
