"""Weather for upcoming stations - honest about what is and is not available.

* Historical replay uses the archive weather already attached to the stop table
  (observed after the fact; labelled as such).
* Live-style prediction can request an hourly *forecast* from Open-Meteo for each station's
  coordinates. If the request fails, the station has no coordinates, or the hour is outside
  the forecast window, the weather stays MISSING (NaN) and the model receives an explicit
  missing flag. Nothing is estimated or invented.
"""
from __future__ import annotations

import json
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

from src.utils import config

HOURLY_FIELDS = "temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m"
_VARS = ["temperature", "humidity", "precipitation", "wind_speed"]


def load_station_coordinates(path=None) -> dict:
    """``{station_code: (latitude, longitude)}`` from stations.json (zero/missing coordinates skipped)."""
    path = path or config.STATIONS_JSON
    try:
        with open(path, "r", encoding="utf-8") as handle:
            stations = json.load(handle)
    except (OSError, ValueError):
        return {}
    coords = {}
    for station in stations:
        point = station.get("coordinates") or {}
        lat, lon = point.get("latitude"), point.get("longitude")
        if lat and lon:
            coords[str(station.get("code")).strip()] = (float(lat), float(lon))
    return coords


def _http_get_json(url: str):
    request = urllib.request.Request(url, headers={"User-Agent": "RailPulse/2.0"})
    with urllib.request.urlopen(request, timeout=config.WEATHER_TIMEOUT_SECONDS) as response:
        return json.load(response)


def fetch_forecast_hourly(lat: float, lon: float, fetcher=None):
    """Hourly forecast DataFrame (naive IST timestamps) or None when unavailable."""
    params = {
        "latitude": f"{lat:.4f}",
        "longitude": f"{lon:.4f}",
        "hourly": HOURLY_FIELDS,
        "timezone": config.TIMEZONE,
        "past_days": 2,
        "forecast_days": 7,
    }
    url = config.FORECAST_API_URL + "?" + urllib.parse.urlencode(params)
    try:
        payload = (fetcher or _http_get_json)(url)
        hourly = payload["hourly"]
        frame = pd.DataFrame({
            "ts": pd.to_datetime(hourly["time"]),
            "temperature": hourly["temperature_2m"],
            "humidity": hourly["relative_humidity_2m"],
            "precipitation": hourly["precipitation"],
            "wind_speed": hourly["wind_speed_10m"],
        })
    except Exception:
        return None
    for var in _VARS:
        low, high = config.WEATHER_RANGES[var]
        values = pd.to_numeric(frame[var], errors="coerce")
        frame[var] = values.where((values >= low) & (values <= high))
    return frame


def attach_forecast_weather(journey: pd.DataFrame, coords: dict | None = None, fetcher=None):
    """Fill the weather columns of a journey from forecasts. Returns ``(journey, status)``.

    Missing/failed stations keep NaN weather. ``status`` says how many stations were covered.
    """
    out = journey.copy()
    if not config.live_weather_enabled():
        return out, {"enabled": False, "requested": 0, "available": 0, "failed": [], "source": "Open-Meteo forecast"}
    coords = load_station_coordinates() if coords is None else coords
    stations = sorted(set(out["station_code"].astype(str)))
    frames, failed = {}, []
    for code in stations:
        if code not in coords:
            failed.append(code)
            continue
        frame = fetch_forecast_hourly(*coords[code], fetcher=fetcher)
        if frame is None:
            failed.append(code)
        else:
            frames[code] = frame.drop_duplicates("ts").set_index("ts")

    def fill(time_col, prefix):
        hours = out[time_col].dt.tz_localize(None).dt.floor("h")
        for var in _VARS:
            column = f"{prefix}{var}"
            values = np.full(len(out), np.nan)
            for i, (code, hour) in enumerate(zip(out["station_code"].astype(str), hours)):
                frame = frames.get(code)
                if frame is None or pd.isna(hour) or hour not in frame.index:
                    continue
                values[i] = frame.at[hour, var]
            out[column] = values

    fill("scheduled_departure", "")
    fill("scheduled_arrival", "arr_")
    out["weather_missing"] = out["temperature"].isna().astype(int)
    out["arr_weather_missing"] = out["arr_temperature"].isna().astype(int)
    status = {
        "enabled": True,
        "requested": len(stations),
        "available": len(frames),
        "failed": failed,
        "source": "Open-Meteo forecast (hourly, station coordinates)",
    }
    return out, status


def clear_weather(journey: pd.DataFrame) -> pd.DataFrame:
    """Return the journey with all weather marked missing (used when weather is switched off)."""
    out = journey.copy()
    for var in _VARS:
        out[var] = np.nan
        out[f"arr_{var}"] = np.nan
    out["weather_missing"] = 1
    out["arr_weather_missing"] = 1
    return out
