"""天气数据源：Open-Meteo 实时数据 + 可离线运行的确定性 fixture。

数据源不属于工具协议，它只是 handler 内部的依赖。Runtime 只关心 handler 返回的
WeatherQueryOutput 是否通过 Output Schema 校验。
"""

from __future__ import annotations

import hashlib
import math
import os
import random
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

import httpx

from .contracts import (
    CurrentWeather,
    DailyPoint,
    HourlyPoint,
    ToolErrorCode,
    ToolFailure,
    WeatherQueryInput,
    WeatherQueryOutput,
)

GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

#: WMO weather code -> (中文描述, 图标 key)
WMO_CONDITIONS: dict[int, tuple[str, str]] = {
    0: ("晴", "clear"),
    1: ("晴间多云", "partly"),
    2: ("多云", "cloudy"),
    3: ("阴", "overcast"),
    45: ("雾", "fog"),
    48: ("雾凇", "fog"),
    51: ("小毛毛雨", "drizzle"),
    53: ("毛毛雨", "drizzle"),
    55: ("强毛毛雨", "drizzle"),
    56: ("冻毛毛雨", "drizzle"),
    57: ("强冻毛毛雨", "drizzle"),
    61: ("小雨", "rain"),
    63: ("中雨", "rain"),
    65: ("大雨", "rain"),
    66: ("冻雨", "rain"),
    67: ("强冻雨", "rain"),
    71: ("小雪", "snow"),
    73: ("中雪", "snow"),
    75: ("大雪", "snow"),
    77: ("雪粒", "snow"),
    80: ("阵雨", "rain"),
    81: ("强阵雨", "rain"),
    82: ("暴雨", "rain"),
    85: ("阵雪", "snow"),
    86: ("强阵雪", "snow"),
    95: ("雷阵雨", "thunder"),
    96: ("雷阵雨伴冰雹", "thunder"),
    99: ("强雷暴伴冰雹", "thunder"),
}


def describe_weather(code: int) -> tuple[str, str]:
    return WMO_CONDITIONS.get(code, ("未知天气", "cloudy"))


@dataclass(frozen=True)
class GeoPlace:
    name: str
    region: str
    country: str
    latitude: float
    longitude: float
    timezone: str


class WeatherService:
    """天气查询服务。WEATHER_SOURCE=auto|live|fixture 控制数据来源。"""

    def __init__(self, source_mode: str | None = None, timeout_s: float = 6.0) -> None:
        self.source_mode = (source_mode or os.getenv("WEATHER_SOURCE", "auto")).lower()
        self.timeout_s = timeout_s
        self._geo_cache: dict[str, GeoPlace] = {}

    async def query(self, params: WeatherQueryInput) -> WeatherQueryOutput:
        if self.source_mode == "fixture":
            return _fixture_output(params)
        try:
            return await self._live_output(params)
        except ToolFailure:
            if self.source_mode == "live":
                raise
            # auto：网络不可用时降级为演示数据，并用 source 字段把事实告诉模型
            return _fixture_output(params)

    async def geocode(self, city: str) -> GeoPlace:
        key = city.strip().lower()
        if key in self._geo_cache:
            return self._geo_cache[key]
        params = {
            "name": city,
            "count": 1,
            "language": "zh",
            "format": "json",
        }
        try:
            async with httpx.AsyncClient(timeout=self.timeout_s) as client:
                resp = await client.get(GEOCODE_URL, params=params)
                resp.raise_for_status()
                payload = resp.json()
        except httpx.TimeoutException as exc:
            raise ToolFailure.of(
                ToolErrorCode.TIMEOUT, "地理编码服务超时", "稍后重试，或改用 WEATHER_SOURCE=fixture"
            ) from exc
        except httpx.HTTPError as exc:
            raise ToolFailure.of(
                ToolErrorCode.UPSTREAM_ERROR, f"地理编码服务不可用：{exc}", "检查网络后重试"
            ) from exc

        results = payload.get("results") or []
        if not results:
            raise ToolFailure.of(
                ToolErrorCode.NOT_FOUND,
                f"未找到城市：{city}",
                "请让用户提供更完整的城市名称，例如「上海」或「Tokyo」",
                retryable=False,
            )
        item = results[0]
        place = GeoPlace(
            name=str(item.get("name", city)),
            region=str(item.get("admin1") or ""),
            country=str(item.get("country") or ""),
            latitude=float(item["latitude"]),
            longitude=float(item["longitude"]),
            timezone=str(item.get("timezone") or "auto"),
        )
        self._geo_cache[key] = place
        return place

    async def _live_output(self, params: WeatherQueryInput) -> WeatherQueryOutput:
        place = await self.geocode(params.city)
        query = {
            "latitude": place.latitude,
            "longitude": place.longitude,
            "current": ",".join(
                [
                    "temperature_2m",
                    "relative_humidity_2m",
                    "apparent_temperature",
                    "weather_code",
                    "wind_speed_10m",
                ]
            ),
            "hourly": "temperature_2m,precipitation_probability,weather_code",
            "daily": ",".join(
                [
                    "weather_code",
                    "temperature_2m_max",
                    "temperature_2m_min",
                    "precipitation_probability_max",
                ]
            ),
            "timezone": "auto",
            "forecast_days": params.days,
            "temperature_unit": params.unit,
        }
        try:
            async with httpx.AsyncClient(timeout=self.timeout_s) as client:
                resp = await client.get(FORECAST_URL, params=query)
                resp.raise_for_status()
                payload = resp.json()
        except httpx.TimeoutException as exc:
            raise ToolFailure.of(ToolErrorCode.TIMEOUT, "天气服务超时", "可重试") from exc
        except httpx.HTTPError as exc:
            raise ToolFailure.of(
                ToolErrorCode.UPSTREAM_ERROR, f"天气服务不可用：{exc}", "可重试"
            ) from exc

        current_raw = payload.get("current") or {}
        hourly_raw = payload.get("hourly") or {}
        daily_raw = payload.get("daily") or {}
        if not current_raw or not daily_raw:
            raise ToolFailure.of(
                ToolErrorCode.UPSTREAM_ERROR, "天气服务返回结构不完整", "可重试"
            )

        code = int(current_raw.get("weather_code", 0))
        condition, icon = describe_weather(code)
        current = CurrentWeather(
            observed_at=str(current_raw.get("time", "")),
            temperature=float(current_raw.get("temperature_2m", 0.0)),
            feels_like=float(current_raw.get("apparent_temperature", 0.0)),
            humidity=int(current_raw.get("relative_humidity_2m", 0) or 0),
            wind_speed=float(current_raw.get("wind_speed_10m", 0.0) or 0.0),
            precipitation_probability=int(
                (hourly_raw.get("precipitation_probability") or [0])[0] or 0
            ),
            weather_code=code,
            condition=condition,
            icon=icon,
        )

        hourly_times = hourly_raw.get("time") or []
        hourly_temps = hourly_raw.get("temperature_2m") or []
        hourly_probs = hourly_raw.get("precipitation_probability") or []
        hourly_codes = hourly_raw.get("weather_code") or []
        # 逐小时序列从当天 00:00 开始，这里裁到"当前小时"起的 24 小时
        current_hour = str(current_raw.get("time", ""))[:13]
        start = next(
            (i for i, label in enumerate(hourly_times) if str(label)[:13] >= current_hour),
            0,
        )
        hourly: list[HourlyPoint] = []
        for idx in range(start, min(start + 24, len(hourly_times))):
            time_label = hourly_times[idx]
            hour_code = int(hourly_codes[idx] or 0) if idx < len(hourly_codes) else 0
            hourly.append(
                HourlyPoint(
                    time=str(time_label),
                    temperature=float(hourly_temps[idx] or 0.0)
                    if idx < len(hourly_temps)
                    else 0.0,
                    precipitation_probability=int(hourly_probs[idx] or 0)
                    if idx < len(hourly_probs)
                    else 0,
                    weather_code=hour_code,
                    condition=describe_weather(hour_code)[0],
                )
            )

        daily_times = daily_raw.get("time") or []
        daily_max = daily_raw.get("temperature_2m_max") or []
        daily_min = daily_raw.get("temperature_2m_min") or []
        daily_probs = daily_raw.get("precipitation_probability_max") or []
        daily_codes = daily_raw.get("weather_code") or []
        daily: list[DailyPoint] = []
        for idx, day_label in enumerate(daily_times):
            day_code = int(daily_codes[idx] or 0) if idx < len(daily_codes) else 0
            day_condition, day_icon = describe_weather(day_code)
            daily.append(
                DailyPoint(
                    date=str(day_label),
                    temp_max=float(daily_max[idx] or 0.0) if idx < len(daily_max) else 0.0,
                    temp_min=float(daily_min[idx] or 0.0) if idx < len(daily_min) else 0.0,
                    precipitation_probability=int(daily_probs[idx] or 0)
                    if idx < len(daily_probs)
                    else 0,
                    weather_code=day_code,
                    condition=day_condition,
                    icon=day_icon,
                )
            )

        if not hourly or not daily:
            raise ToolFailure.of(
                ToolErrorCode.UPSTREAM_ERROR, "天气服务返回空序列", "可重试"
            )

        return WeatherQueryOutput(
            city=place.name or params.city,
            region=place.region,
            country=place.country,
            timezone=str(payload.get("timezone") or place.timezone),
            latitude=place.latitude,
            longitude=place.longitude,
            unit=params.unit,
            current=current,
            hourly=hourly,
            daily=daily,
            source="open-meteo",
            fetched_at=datetime.now().astimezone().isoformat(timespec="seconds"),
        )


# ---------------------------------------------------------------------------
# 离线 fixture：同一个城市 + 同一天生成稳定数据，供 CLI / 测试 / 演示使用
# ---------------------------------------------------------------------------


def _fixture_output(params: WeatherQueryInput) -> WeatherQueryOutput:
    now = datetime.now().astimezone().replace(minute=0, second=0, microsecond=0)
    seed_text = f"{params.city.strip().lower()}::{now.date().isoformat()}::{params.unit}"
    seed = int(hashlib.sha256(seed_text.encode("utf-8")).hexdigest()[:12], 16)
    rng = random.Random(seed)

    month = now.month
    season = -11.0 * math.cos((month - 1) / 12 * 6.283)
    base = 20.0 + season + rng.uniform(-4.0, 4.0)
    if params.unit == "fahrenheit":
        base = base * 9 / 5 + 32

    hourly: list[HourlyPoint] = []
    for step in range(24):
        moment = now + timedelta(hours=step)
        amplitude = 5.0 if params.unit == "celsius" else 9.0
        daily_wave = math.sin((moment.hour - 9) / 24 * 6.283)
        temp = round(base + amplitude * daily_wave + rng.uniform(-0.8, 0.8), 1)
        code = rng.choices(
            [0, 1, 2, 3, 61, 63, 80, 95], weights=[35, 20, 18, 10, 8, 4, 3, 2]
        )[0]
        hourly.append(
            HourlyPoint(
                time=moment.strftime("%Y-%m-%dT%H:00"),
                temperature=temp,
                precipitation_probability=rng.choice([0, 0, 10, 20, 35, 55, 75]),
                weather_code=code,
                condition=describe_weather(code)[0],
            )
        )

    daily: list[DailyPoint] = []
    for step in range(params.days):
        day = now + timedelta(days=step)
        day_code = rng.choices(
            [0, 1, 2, 3, 61, 80, 95], weights=[30, 22, 20, 12, 10, 4, 2]
        )[0]
        day_condition, day_icon = describe_weather(day_code)
        high = round(base + rng.uniform(2.0, 6.0), 1)
        low = round(base - rng.uniform(2.0, 7.0), 1)
        daily.append(
            DailyPoint(
                date=day.strftime("%Y-%m-%d"),
                temp_max=high,
                temp_min=low,
                precipitation_probability=rng.choice([0, 10, 20, 40, 60, 80]),
                weather_code=day_code,
                condition=day_condition,
                icon=day_icon,
            )
        )

    current_code = hourly[0].weather_code
    current_condition, current_icon = describe_weather(current_code)
    current = CurrentWeather(
        observed_at=hourly[0].time,
        temperature=hourly[0].temperature,
        feels_like=round(hourly[0].temperature - rng.uniform(0.5, 2.5), 1),
        humidity=rng.randint(45, 88),
        wind_speed=round(rng.uniform(3.0, 18.0), 1),
        precipitation_probability=hourly[0].precipitation_probability,
        weather_code=current_code,
        condition=current_condition,
        icon=current_icon,
    )

    return WeatherQueryOutput(
        city=params.city,
        region="演示数据",
        country="--",
        timezone=str(now.tzinfo or "Asia/Shanghai"),
        latitude=0.0,
        longitude=0.0,
        unit=params.unit,
        current=current,
        hourly=hourly,
        daily=daily,
        source="fixture",
        fetched_at=datetime.now().astimezone().isoformat(timespec="seconds"),
    )


def weather_service_from_env() -> WeatherService:
    return WeatherService(source_mode=os.getenv("WEATHER_SOURCE", "auto"))
