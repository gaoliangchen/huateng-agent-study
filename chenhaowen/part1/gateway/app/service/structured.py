"""模型结构化输出的统一定义。

所有需要"模型按固定结构回答"的场景都用这里的 schema 约束输出，
避免各厂商适配器各自定义格式。schema 采用 JSON Schema 写法，
OpenAI、Gemini 等厂商可直接复用，Anthropic 可用等价工具定义。

约定：
- action = search_docs 时，query 为检索语句，answer 为空；
- action = finish 时，answer 为最终回答，query 为空。
"""

from __future__ import annotations

import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, ValidationError

# 统一输出结构：模型必须返回且只返回这三个字段。
AGENT_OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "action": {
            "type": "string",
            "enum": ["search_docs", "finish"],
        },
        "query": {"type": ["string", "null"]},
        "answer": {"type": ["string", "null"]},
    },
    "required": ["action", "query", "answer"],
    "additionalProperties": False,
}


class AgentOutput(BaseModel):
    """与 AGENT_OUTPUT_SCHEMA 一一对应的校验模型。

    用法：AgentOutput.model_validate_json(model_reply)，
    字段缺失、多余字段或 action 取值越界都会直接抛校验错误。
    """

    action: Literal["search_docs", "finish"]
    query: str | None
    answer: str | None

    # 与 schema 的 additionalProperties=false 对齐，多余字段直接报错。
    model_config = ConfigDict(extra="forbid")


def validate_agent_output(text: str) -> list[str]:
    """校验模型输出，返回逐条错误说明；空列表表示通过。

    覆盖三类问题：
    - 字段缺失（required 未满足）；
    - 类型错误（不是 JSON、字段类型不符、多余字段）；
    - 组合冲突（action 与 query / answer 的取值矛盾）。
    """

    try:
        data = json.loads(text)
    except (TypeError, ValueError):
        return ["输出不是合法 JSON"]

    try:
        output = AgentOutput.model_validate(data)
    except ValidationError as exc:
        return [
            f"{'.'.join(str(part) for part in error['loc']) or 'root'}: {error['msg']}"
            for error in exc.errors()
        ]

    if output.action == "search_docs":
        if not output.query:
            return ["action 为 search_docs 时 query 不能为空"]
        if output.answer is not None:
            return ["action 为 search_docs 时 answer 必须为 null"]
    else:
        if not output.answer:
            return ["action 为 finish 时 answer 不能为空"]
        if output.query is not None:
            return ["action 为 finish 时 query 必须为 null"]
    return []
