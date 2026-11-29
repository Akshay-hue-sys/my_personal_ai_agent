from __future__ import annotations

import logging
import ssl
import traceback
import uuid
from typing import TYPE_CHECKING

import certifi
import httpx
from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from ai_agent.database import PostgresStore

logger = logging.getLogger("ai_agent.weather")
SSL_CONTEXT = ssl.create_default_context(cafile=certifi.where())


class WeatherReport(BaseModel):
    """Structured weather report returned by Open-Meteo."""

    city: str
    country: str
    latitude: float
    longitude: float
    temperature_c: float = Field(description="Current air temperature in Celsius")
    apparent_temperature_c: float = Field(description="Feels-like temperature in Celsius")
    humidity_percent: int = Field(description="Relative humidity percentage")
    wind_speed_kmh: float = Field(description="Wind speed in km/h")
    weather_summary: str


WMO_WEATHER_CODES: dict[int, str] = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Fog",
    48: "Depositing rime fog",
    51: "Light drizzle",
    53: "Moderate drizzle",
    55: "Dense drizzle",
    61: "Slight rain",
    63: "Moderate rain",
    65: "Heavy rain",
    71: "Slight snow fall",
    73: "Moderate snow fall",
    75: "Heavy snow fall",
    80: "Slight rain showers",
    81: "Moderate rain showers",
    82: "Violent rain showers",
    95: "Thunderstorm",
}


async def get_current_weather(
    city: str,
    db: PostgresStore | None = None,
    session_id: uuid.UUID | None = None,
) -> WeatherReport:
    """Fetch real-time weather conditions for any city using Open-Meteo and log to PostgreSQL."""
    try:
        async with httpx.AsyncClient(timeout=15.0, verify=SSL_CONTEXT) as client:
            geo_resp = await client.get(
                "https://geocoding-api.open-meteo.com/v1/search",
                params={"name": city, "count": 1, "language": "en", "format": "json"},
            )
            geo_resp.raise_for_status()
            geo_data = geo_resp.json()

            results = geo_data.get("results")
            if not results:
                raise ValueError(f"City '{city}' could not be geocoded.")

            place = results[0]
            lat = float(place["latitude"])
            lon = float(place["longitude"])

            weather_resp = await client.get(
                "https://api.open-meteo.com/v1/forecast",
                params={
                    "latitude": lat,
                    "longitude": lon,
                    "current": (
                        "temperature_2m,relative_humidity_2m,"
                        "apparent_temperature,weather_code,wind_speed_10m"
                    ),
                    "timezone": "auto",
                },
            )
            weather_resp.raise_for_status()
            current = weather_resp.json()["current"]

            code = int(current.get("weather_code", -1))
            summary = WMO_WEATHER_CODES.get(code, f"Weather code {code}")

            report = WeatherReport(
                city=place["name"],
                country=place.get("country", "Unknown"),
                latitude=lat,
                longitude=lon,
                temperature_c=float(current["temperature_2m"]),
                apparent_temperature_c=float(current["apparent_temperature"]),
                humidity_percent=int(current["relative_humidity_2m"]),
                wind_speed_kmh=float(current["wind_speed_10m"]),
                weather_summary=summary,
            )

        logger.info(
            "Weather search succeeded for '%s' -> %s°C (%s)",
            city,
            report.temperature_c,
            report.weather_summary,
        )
        if db is not None:
            await db.log_weather_search(
                session_id=session_id,
                city_query=city,
                status="success",
                resolved_location=f"{report.city}, {report.country}",
                temperature_c=report.temperature_c,
                weather_summary=report.weather_summary,
                raw_response=report.model_dump(),
            )
        return report

    except Exception as exc:
        tb = traceback.format_exc()
        logger.error("Weather search failed for '%s': %s\n%s", city, exc, tb)
        if db is not None:
            await db.log_weather_search(
                session_id=session_id,
                city_query=city,
                status="failed",
                error_message=f"{type(exc).__name__}: {exc}",
            )
            await db.log_system_error(
                component="tools_weather.get_current_weather",
                error_type=type(exc).__name__,
                error_message=str(exc),
                traceback_text=tb,
                context={"city": city},
            )
        raise
