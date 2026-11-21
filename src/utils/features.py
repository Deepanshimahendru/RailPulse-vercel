"""Shared feature definition used by BOTH training and prediction.

Core idea: a *pair row* describes "the train is at stop i (current) and we want the
arrival delay at stop i+1 (next)". Every feature of a pair row uses only

* information about stops up to and including the current one (observed delays),
* the published *schedule* of the next stop, and
* weather at the next station for its scheduled arrival hour.

Nothing about the next stop's actual times is ever a feature (that is the target).

Missing-data policy (explicit, never silent):
* the current delay must be observed - otherwise the pair is not predictable;
* other missing numeric inputs become ``config.MISSING_SENTINEL`` plus an explicit
  ``*_missing`` indicator (previous delay, weather);
* missing categories become the text "Unknown".
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils import config

JOURNEY_KEY = ["train_number", "start_date"]

WEATHER_FEATURES = [
    "temperature", "humidity", "precipitation", "wind_speed", "weather_missing",
    "next_temperature", "next_humidity", "next_precipitation", "next_wind_speed",
    "next_weather_missing",
]

# Columns that must never be model inputs (they contain, or are derived from, the
# outcome being predicted, or are only known after the journey).
FORBIDDEN_FEATURES = frozenset({
    "arrival_delay_min", "departure_delay_min", "actual_arrival", "actual_departure",
    "next_actual_arrival", "target_delay", "delay_change", "run_quality", "status",
    "arrival_reported", "departure_reported", "arrival_observed", "departure_observed",
    "t_pred", "t_target", "observed_delay", "observed_time",
})

STOP_REQUIRED_COLUMNS = JOURNEY_KEY + [
    "seq", "route_pos", "station_code", "category", "status",
    "scheduled_arrival", "scheduled_departure", "actual_arrival", "actual_departure",
    "arrival_delay_min", "departure_delay_min", "is_origin", "is_destination",
    "rush_hour_flag", "weekend_flag",
]
STOP_WEATHER_COLUMNS = [
    "temperature", "humidity", "precipitation", "wind_speed",
    "arr_temperature", "arr_humidity", "arr_precipitation", "arr_wind_speed",
]


class MissingCurrentDelayError(ValueError):
    """Raised when a model input would require inventing the current delay."""


# --------------------------------------------------------------------------
# Feature lists
# --------------------------------------------------------------------------
def get_feature_lists(use_weather: bool = True):
    """Return ``(categorical, numeric)`` model features in their fixed order."""
    categorical = ["category", "station_code", "state", "next_station_code", "next_state"]
    numeric = [
        "seq", "scheduled_arrival_hour", "scheduled_departure_hour",
        "previous_station_delay", "previous_delay_missing", "current_station_delay",
        "current_is_origin", "rush_hour_flag",
    ]
    if config.USE_WEEKEND_FEATURE:
        numeric.append("weekend_flag")
    if config.USE_HOLIDAY_FEATURE:
        numeric.append("holiday_flag")
    numeric += [
        "scheduled_running_time_min", "current_dwell_min",
        "next_scheduled_arrival_hour", "next_is_destination",
    ]
    if use_weather:
        numeric += WEATHER_FEATURES
    forbidden = (set(categorical) | set(numeric)) & FORBIDDEN_FEATURES
    if forbidden:  # defensive: should be impossible
        raise AssertionError(f"Forbidden columns in feature list: {sorted(forbidden)}")
    return categorical, numeric


# --------------------------------------------------------------------------
# Stop-level helpers
# --------------------------------------------------------------------------
def add_observed_delay(stops: pd.DataFrame) -> pd.DataFrame:
    """Add ``observed_delay`` / ``observed_time``.

    For a normal stop this is the arrival delay/time. The origin has no arrival, so
    its *departure* delay/time is used (flagged by ``current_is_origin`` downstream).
    """
    out = stops.copy()
    origin = out["is_origin"].astype(bool)
    out["observed_delay"] = np.where(origin, out["departure_delay_min"], out["arrival_delay_min"])
    out["observed_time"] = out["actual_arrival"].where(~origin, out["actual_departure"])
    return out


# --------------------------------------------------------------------------
# Pair rows
# --------------------------------------------------------------------------
_NEXT_MAP = {
    "station_code": "next_station_code",
    "state": "next_state",
    "seq": "next_seq",
    "route_pos": "next_route_pos",
    "station_name": "next_station_name",
    "scheduled_arrival": "next_scheduled_arrival",
    "scheduled_departure": "next_scheduled_departure",
    "actual_arrival": "next_actual_arrival",
    "arrival_delay_min": "target_delay",
    "is_destination": "next_is_destination",
    "arr_temperature": "next_temperature",
    "arr_humidity": "next_humidity",
    "arr_precipitation": "next_precipitation",
    "arr_wind_speed": "next_wind_speed",
}


def refresh_derived(pairs: pd.DataFrame) -> pd.DataFrame:
    """Recompute features that depend on values that may be overridden at prediction time."""
    p = pairs
    p["previous_delay_missing"] = p["previous_station_delay"].isna().astype(int)
    p["weather_missing"] = p["temperature"].isna().astype(int)
    p["next_weather_missing"] = p["next_temperature"].isna().astype(int)
    p["delay_change"] = p["target_delay"] - p["current_station_delay"]
    return p


def build_pair_frame(stops: pd.DataFrame) -> pd.DataFrame:
    """Build consecutive-stop pair rows from a stop-level table.

    Only *scheduled* stops take part (route_pos is defined); a pair links route
    position p to p+1 of the same journey. Unscheduled extra stops are ignored.
    The result contains every pair; ``valid_for_prediction`` / ``valid_for_training``
    say which ones may be used.
    """
    missing = [c for c in STOP_REQUIRED_COLUMNS if c not in stops.columns]
    if missing:
        raise ValueError(f"Stop table is missing required columns: {missing}")

    s = stops.copy()
    for col in STOP_WEATHER_COLUMNS:
        if col not in s.columns:
            s[col] = np.nan
    for col in ("state", "station_name", "train_name"):
        if col not in s.columns:
            s[col] = None
    if "holiday_flag" not in s.columns:
        s["holiday_flag"] = 0

    s = s[s["route_pos"].notna()].copy()
    # recomputed below from the same definitions (avoids column collisions)
    s = s.drop(columns=[c for c in ("previous_station_delay", "observed_delay", "observed_time") if c in s.columns])
    s["_pos"] = s["route_pos"].astype(int)
    s = add_observed_delay(s)

    prev = s[JOURNEY_KEY + ["_pos", "observed_delay", "arrival_delay_min"]].copy()
    prev["_pos"] = prev["_pos"] + 1
    prev = prev.rename(columns={
        "observed_delay": "previous_station_delay",
        "arrival_delay_min": "previous_arrival_delay_min",
    })
    pairs = s.merge(prev, on=JOURNEY_KEY + ["_pos"], how="left")

    nxt = s[JOURNEY_KEY + ["_pos"] + list(_NEXT_MAP)].rename(columns=_NEXT_MAP)
    nxt["_pos"] = nxt["_pos"] - 1
    pairs = pairs.merge(nxt, on=JOURNEY_KEY + ["_pos"], how="inner")

    pairs["current_station_delay"] = pairs["observed_delay"]
    pairs["current_is_origin"] = pairs["is_origin"].astype(int)
    pairs["next_is_destination"] = pairs["next_is_destination"].astype(int)
    pairs["scheduled_arrival_hour"] = pairs["scheduled_arrival"].dt.hour
    pairs["scheduled_departure_hour"] = pairs["scheduled_departure"].dt.hour
    pairs["next_scheduled_arrival_hour"] = pairs["next_scheduled_arrival"].dt.hour
    pairs["scheduled_running_time_min"] = (
        pairs["next_scheduled_arrival"] - pairs["scheduled_departure"]
    ).dt.total_seconds() / 60.0
    pairs["current_dwell_min"] = (
        pairs["scheduled_departure"] - pairs["scheduled_arrival"]
    ).dt.total_seconds() / 60.0
    pairs["t_pred"] = pairs["observed_time"]
    pairs["t_target"] = pairs["next_actual_arrival"]

    refresh_derived(pairs)

    pairs["current_delay_observed"] = pairs["current_station_delay"].notna()
    pairs["next_has_scheduled_arrival"] = pairs["next_scheduled_arrival"].notna()
    pairs["schedule_ok"] = (pairs["scheduled_running_time_min"] >= 0).fillna(False)
    pairs["valid_for_prediction"] = (
        pairs["current_delay_observed"] & pairs["next_has_scheduled_arrival"] & pairs["schedule_ok"]
    )
    pairs["target_observed"] = pairs["target_delay"].notna()
    pairs["time_order_ok"] = ~(pairs["t_target"] < pairs["t_pred"]).fillna(False)
    pairs["valid_for_training"] = (
        pairs["valid_for_prediction"] & pairs["target_observed"] & pairs["time_order_ok"]
    )
    return pairs.sort_values(JOURNEY_KEY + ["_pos"], kind="mergesort").reset_index(drop=True)


# --------------------------------------------------------------------------
# Model matrix + prediction
# --------------------------------------------------------------------------
def make_model_matrix(pairs: pd.DataFrame, feature_lists=None, strict: bool = True) -> pd.DataFrame:
    """Turn pair rows into the exact model input (same columns/order for train & predict)."""
    categorical, numeric = feature_lists or get_feature_lists()
    df = pairs.copy()

    if strict and df["current_station_delay"].isna().any():
        count = int(df["current_station_delay"].isna().sum())
        raise MissingCurrentDelayError(
            f"{count} row(s) have no observed current delay. Prediction is refused; "
            "the current delay is never imputed."
        )

    out = pd.DataFrame(index=df.index)
    for col in categorical:
        series = df[col] if col in df.columns else pd.Series(None, index=df.index, dtype=object)
        out[col] = series.where(series.notna(), "Unknown").astype(str)
    for col in numeric:
        if col not in df.columns:
            raise ValueError(f"Model input column missing: {col}")
        values = pd.to_numeric(df[col], errors="coerce").astype(float)
        out[col] = values.fillna(config.MISSING_SENTINEL)
    return out[list(categorical) + list(numeric)]


def predict_next_delay(model, pairs: pd.DataFrame, feature_lists=None, target_mode: str = "delta"):
    """Predicted arrival delay (minutes) at the next stop for each pair row."""
    X = make_model_matrix(pairs, feature_lists)
    raw = np.asarray(model.predict(X), dtype=float)
    if target_mode == "delta":
        return raw + X["current_station_delay"].to_numpy(dtype=float)
    return raw
