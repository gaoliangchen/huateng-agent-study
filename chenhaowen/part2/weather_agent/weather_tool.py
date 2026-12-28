"""get_weather 工具装配：Schema + 权限 + 风险 + 私有 handler。"""

from __future__ import annotations

from .contracts import (
    AgentTool,
    ExecutionContext,
    RiskLevel,
    ToolDefinition,
    WeatherQueryInput,
    WeatherQueryOutput,
)
from .data_source import WeatherService, weather_service_from_env

_service: WeatherService = weather_service_from_env()


def get_weather_service() -> WeatherService:
    return _service


def configure_weather_service(service: WeatherService) -> None:
    """便于 CLI / 测试替换数据源（例如强制 fixture）。"""
    global _service
    _service = service


async def query_weather(
    params: WeatherQueryInput, ctx: ExecutionContext
) -> WeatherQueryOutput:
    """只读业务实现：参数已由 Runtime 按 Input Schema 校验，这里不再相信原始 JSON。"""
    return await _service.query(params)


WEATHER_TOOL = AgentTool(
    definition=ToolDefinition(
        name="get_weather",
        description=(
            "查询指定城市的实时天气与未来 1-7 天预报，返回当前温度、体感温度、湿度、风速、"
            "逐小时温度与降水概率、每日最高最低温。只读取天气数据，不能修改任何账户、订单或设备状态。"
            "当用户询问天气、气温、是否下雨、穿衣或出行建议时使用；需要用户所在城市时先询问城市名。"
        ),
        input_model=WeatherQueryInput,
        output_model=WeatherQueryOutput,
        permission="weather:read",
        risk=RiskLevel.LOW,
        timeout_s=8.0,
        idempotent=True,
        max_attempts=2,
    ),
    handler=query_weather,
)
