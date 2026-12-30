"""Stop-level feature engineering for RailPulse.

Reads the cleaned railway data (``data/processed/railway_clean.parquet``, produced by
``python -m src.data_preprocessing``) and adds, per stop:

* ``state`` / ``station_name`` from the station-state mapping,
* ``rush_hour_flag``, ``weekend_flag`` (existing logic, unchanged),
* ``holiday_flag`` (existing state-wise logic kept; the calendar is currently empty so
  the flag is 0 everywhere and is NOT used as a model feature - see config),
* hourly weather at the stop's scheduled departure hour (existing columns
  ``temperature``, ``humidity``, ``precipitation``, ``wind_speed``) and at its
  scheduled arrival hour (new ``arr_*`` columns, used for the next-station features),
* ``observed_delay`` and ``previous_station_delay`` (previous *scheduled* stop).

Weather that is absent or physically implausible stays missing (NaN) with an explicit
``weather_missing`` flag. Nothing is invented.

Run from the project root:  python -m src.feature_engineering
"""
from __future__ import annotations

import json
from datetime import datetime

import numpy as np
import pandas as pd

from src.utils import config
from src.utils.features import JOURNEY_KEY, add_observed_delay
from src.utils.helpers import backup_file, ensure_dir, read_parquet_file, to_jsonable, write_parquet_file

WEATHER_VARS = ["temperature", "humidity", "precipitation", "wind_speed"]


# --------------------------------------------------------------------------
# Loading helpers
# --------------------------------------------------------------------------
def load_station_mapping(path=None) -> pd.DataFrame:
    frame = pd.read_csv(path or config.STATION_STATE_FILE, dtype={"station_code": str})
    frame["station_code"] = frame["station_code"].astype(str).str.strip()
    return frame.drop_duplicates("station_code")


def load_holiday_calendar(path=None) -> pd.DataFrame:
    """Load the holiday calendar; an empty/header-only file is valid (no holidays known)."""
    frame = pd.read_csv(path or config.HOLIDAY_CALENDAR_FILE)
    for column in ("date", "state", "holiday_name"):
        if column not in frame.columns:
            frame[column] = pd.Series(dtype=object)
    if len(frame):
        frame["date"] = pd.to_datetime(frame["date"]).dt.date
    return frame[["date", "state", "holiday_name"]]


# --------------------------------------------------------------------------
# Feature steps
# --------------------------------------------------------------------------
def add_state_and_names(stops: pd.DataFrame, mapping: pd.DataFrame | None) -> pd.DataFrame:
    out = stops.copy()
    out["station_code"] = out["station_code"].astype(str)
    out = out.drop(columns=[c for c in ("state", "station_name") if c in out.columns])
    if mapping is None:
        out["state"] = None
        out["station_name"] = out["station_code"]
        return out
    lookup = mapping.rename(columns={"name": "station_name"})[["station_code", "station_name", "state"]]
    out = out.merge(lookup, on="station_code", how="left")
    out["station_name"] = out["station_name"].where(out["station_name"].notna(), out["station_code"])
    return out


def add_calendar_features(stops: pd.DataFrame, holiday: pd.DataFrame | None) -> pd.DataFrame:
    """Add rush-hour, weekend and holiday flags."""
    out = stops.copy()

    hour = out["scheduled_departure"].dt.hour
    out["rush_hour_flag"] = (
        ((hour >= 6) & (hour < 10)) |
        ((hour >= 17) & (hour < 20))
    ).astype(int)

    out["weekend_flag"] = (
        pd.to_datetime(out["start_date"]).dt.day_of_week >= 5
    ).astype(int)

    out["holiday_flag"] = 0

    if holiday is not None and len(holiday):
        keys = holiday[["date", "state"]].drop_duplicates()

        national_dates = set(
            keys.loc[keys["state"] == "ALL", "date"]
        )

        state_holidays = set(
            zip(
                keys.loc[keys["state"] != "ALL", "date"],
                keys.loc[keys["state"] != "ALL", "state"],
            )
        )

        departure_dates = out["scheduled_departure"].dt.date

        out["holiday_flag"] = [
            int((day, state) in state_holidays or day in national_dates)
            for day, state in zip(departure_dates, out["state"])
        ]

    return out


def _attach_weather(stops, weather, time_column, prefix):
    """Left-join hourly weather on (station, floor(hour of time_column))."""
    names = [f"{prefix}{v}" for v in WEATHER_VARS]
    if weather is None:
        for name in names:
            stops[name] = np.nan
        return {"matched": 0, "out_of_range_set_missing": 0}

    hour = stops[time_column].dt.tz_localize(None).dt.floor("h")
    keys = pd.DataFrame({"station_code": stops["station_code"].astype(str).to_numpy(), "ts": hour.to_numpy()})
    joined = keys.merge(weather, on=["station_code", "ts"], how="left")
    out_of_range = 0
    for var, name in zip(WEATHER_VARS, names):
        values = pd.to_numeric(joined[var], errors="coerce").to_numpy(dtype=float, copy=True)
        low, high = config.WEATHER_RANGES[var]
        bad = (values < low) | (values > high)
        out_of_range += int(np.nansum(bad))
        values[bad] = np.nan
        stops[name] = values
    matched = int(pd.Series(stops[names[0]]).notna().sum())
    return {"matched": matched, "out_of_range_set_missing": out_of_range}


def add_weather(stops: pd.DataFrame, weather: pd.DataFrame | None):
    """Attach observed (archive) weather. Returns (stops, report)."""
    out = stops.copy()
    prepared = None
    if weather is not None:
        prepared = weather.copy()
        prepared["station_code"] = prepared["station_code"].astype(str)
        prepared["ts"] = pd.to_datetime(prepared["timestamp"])
        prepared = prepared.drop(columns=["timestamp"]).drop_duplicates(["station_code", "ts"])
    dep = _attach_weather(out, prepared, "scheduled_departure", "")
    arr = _attach_weather(out, prepared, "scheduled_arrival", "arr_")
    out["weather_missing"] = out["temperature"].isna().astype("int8")
    out["arr_weather_missing"] = out["arr_temperature"].isna().astype("int8")
    report = {
        "departure_hour_weather_matched_rows": dep["matched"],
        "arrival_hour_weather_matched_rows": arr["matched"],
        "values_outside_plausible_range_set_missing": dep["out_of_range_set_missing"] + arr["out_of_range_set_missing"],
        "rows_without_departure_weather": int(out["weather_missing"].sum()),
        "rows_without_arrival_weather": int(out["arr_weather_missing"].sum()),
        "source_note": (
            "Archive weather (Open-Meteo reanalysis) at the station's coordinates. It is observed "
            "after the fact; for live use a forecast is needed and will differ."
        ),
    }
    return out, report


def add_previous_delay(stops: pd.DataFrame) -> pd.DataFrame:
    """``previous_station_delay`` = observed delay at the previous *scheduled* stop."""
    out = add_observed_delay(stops)
    prev = out.loc[out["route_pos"].notna(), JOURNEY_KEY + ["route_pos", "observed_delay"]].copy()
    prev["route_pos"] = prev["route_pos"].astype(int) + 1
    prev = prev.rename(columns={"observed_delay": "previous_station_delay"})
    key_pos = out["route_pos"].astype("Int64")
    left = out[JOURNEY_KEY].copy()
    left["route_pos"] = key_pos
    joined = left.merge(prev.assign(route_pos=prev["route_pos"].astype("Int64")), on=JOURNEY_KEY + ["route_pos"], how="left")
    out["previous_station_delay"] = joined["previous_station_delay"].to_numpy()
    return out


# --------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------
def build_stop_features(clean, weather=None, mapping=None, holiday=None):
    """Return ``(stops, report)``: cleaned stops plus all stop-level features."""
    stops = clean.copy()
    stops = add_state_and_names(stops, mapping)
    stops = add_calendar_features(stops, holiday)
    stops, weather_report = add_weather(stops, weather)
    stops = add_previous_delay(stops)
    stops = stops.sort_values(JOURNEY_KEY + ["seq"], kind="mergesort").reset_index(drop=True)
    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "rows": int(len(stops)),
        "rows_without_state": int(stops["state"].isna().sum()),
        "holiday_calendar_rows": 0 if holiday is None else int(len(holiday)),
        "holiday_flag_sum": int(stops["holiday_flag"].sum()),
        "holiday_note": (
            "Holiday logic is kept but the calendar is empty, so holiday_flag carries no "
            "information and is not used as a model feature."
            if (holiday is None or len(holiday) == 0)
            else "Holiday calendar present; feature remains OFF until validated (config.USE_HOLIDAY_FEATURE)."
        ),
        "weather": weather_report,
    }
    return stops, report


def load_stop_features():
    """Build the stop-level feature table from the project's data files."""
    clean = read_parquet_file(config.CLEAN_RAILWAY_FILE)
    weather = read_parquet_file(config.WEATHER_FILE) if config.WEATHER_FILE.exists() else None
    mapping = load_station_mapping() if config.STATION_STATE_FILE.exists() else None
    holiday = load_holiday_calendar() if config.HOLIDAY_CALENDAR_FILE.exists() else None
    return build_stop_features(clean, weather, mapping, holiday)


def main():
    stops, report = load_stop_features()
    ensure_dir(config.REPORTS_DIR)
    for path in (config.FEATURES_FILE, config.FEATURE_BUILD_REPORT_FILE):
        backup_file(path)
    write_parquet_file(stops, config.FEATURES_FILE)
    config.FEATURE_BUILD_REPORT_FILE.write_text(json.dumps(to_jsonable(report), indent=2), encoding="utf-8")
    print("Feature engineering completed.")
    print(f"  Rows: {len(stops):,}   Columns: {stops.shape[1]}")
    print(f"  Weather: {report['weather']['rows_without_arrival_weather']:,} stop rows without arrival-hour weather (kept missing)")
    print(f"  Holiday calendar rows: {report['holiday_calendar_rows']} (flag not used as a model feature)")
    print(f"  Saved: {config.FEATURES_FILE}")


if __name__ == "__main__":
    main()
