"""Descriptive delay analytics and the wording of alert flags.

Alerts deliberately separate three things:

* **observed**  - a condition present in the data (weather value, current delay);
* **possible**  - a *possible* contributing factor drawn from data patterns. It is never
                  presented as a confirmed cause;
* **model**     - what the model itself expects.

``info`` entries explain limits (missing weather, chained prediction) and do not raise a flag.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils import config

HIGH_MEDIAN_FLOOR_MIN = 20.0   # a station is only called "historically delayed" above this


def observed_arrival_delays(stops: pd.DataFrame) -> pd.DataFrame:
    """Observed arrival delays at scheduled, non-origin stops."""
    frame = stops[
        stops["route_pos"].notna() & ~stops["is_origin"].astype(bool) & stops["arrival_delay_min"].notna()
    ]
    return frame[["station_code", "arrival_delay_min", "start_date"]]


def station_delay_profile(stops: pd.DataFrame, min_obs: int | None = None) -> pd.DataFrame:
    """Per-station historical arrival-delay summary with a 'high delay' flag."""
    min_obs = config.MIN_OBS_STATION_PROFILE if min_obs is None else min_obs
    obs = observed_arrival_delays(stops)
    if obs.empty:
        return pd.DataFrame(columns=["station_code", "n_obs", "median_delay", "mean_delay", "n_days", "high_delay"])
    grouped = obs.groupby("station_code")
    profile = pd.DataFrame({
        "n_obs": grouped["arrival_delay_min"].size(),
        "median_delay": grouped["arrival_delay_min"].median(),
        "mean_delay": grouped["arrival_delay_min"].mean(),
        "n_days": grouped["start_date"].nunique(),
    }).reset_index()
    eligible = profile["n_obs"] >= min_obs
    threshold = np.inf
    if eligible.any():
        threshold = max(
            float(profile.loc[eligible, "median_delay"].quantile(config.STATION_HIGH_DELAY_QUANTILE)),
            HIGH_MEDIAN_FLOOR_MIN,
        )
    profile["high_delay"] = eligible & (profile["median_delay"] >= threshold)
    return profile


def _fmt(value: float) -> str:
    return f"{value:.1f}".rstrip("0").rstrip(".")


def build_alerts(
    *,
    station_code: str,
    station_label: str,
    step: int,
    predicted_delay: float,
    delay_before: float,
    precipitation: float,
    wind_speed: float,
    weather_missing: bool,
    weather_source: str,
    profile: dict | None,
    history_days: int | None = None,
):
    """Return a list of ``{"kind", "text"}`` dicts for one upcoming station."""
    alerts: list[dict] = []
    source_word = "Forecast" if weather_source == "forecast" else "Archive-recorded"

    if weather_missing:
        alerts.append({
            "kind": "info",
            "text": (
                f"Weather for {station_label} at the scheduled arrival hour is unavailable, so the "
                "weather inputs were marked missing (nothing was estimated)."
            ),
        })
    else:
        if precipitation is not None and not np.isnan(precipitation) and precipitation >= config.RAIN_ALERT_MM:
            alerts.append({
                "kind": "observed",
                "text": f"{source_word} weather: {_fmt(precipitation)} mm/h precipitation near {station_label} at the scheduled arrival hour.",
            })
            alerts.append({
                "kind": "possible",
                "text": "Rainfall may contribute to slower running. This is a possible factor, not a confirmed cause.",
            })
        if wind_speed is not None and not np.isnan(wind_speed) and wind_speed >= config.WIND_ALERT_KMH:
            alerts.append({
                "kind": "observed",
                "text": f"{source_word} weather: wind speed {_fmt(wind_speed)} km/h near {station_label} at the scheduled arrival hour.",
            })
            alerts.append({
                "kind": "possible",
                "text": "Strong wind may affect operations. This is a possible factor, not a confirmed cause.",
            })

    if profile and profile.get("high_delay"):
        days = f" over {history_days} recorded day(s)" if history_days else ""
        alerts.append({
            "kind": "possible",
            "text": (
                f"Historical pattern: arrivals at {station_label} have a median delay of "
                f"{_fmt(profile['median_delay'])} min across {int(profile['n_obs'])} recorded arrivals{days}. "
                "A possible sign of congestion; the cause is not known."
            ),
        })

    growth = predicted_delay - delay_before
    if growth >= config.DELAY_GROWTH_ALERT_MIN:
        alerts.append({
            "kind": "model",
            "text": f"The model expects the delay to grow by about {_fmt(growth)} min between the previous station and {station_label}.",
        })

    if step > 1:
        alerts.append({
            "kind": "info",
            "text": "This estimate is chained: it starts from the model's own earlier prediction, not from a recorded delay, so it is less reliable.",
        })
    return alerts


def has_flag(alerts) -> bool:
    return any(a["kind"] in ("observed", "possible", "model") for a in alerts)
