"""Historical, station-wise delay analysis for one train (no trend or seasonal claims).

The dataset covers only a few days of one year, so "year-wise" analysis shows every
recorded journey date of the chosen year as its own line. Nothing is extrapolated.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def available_years(stops: pd.DataFrame) -> list[int]:
    years = pd.to_datetime(stops["start_date"]).dt.year.dropna().unique()
    return sorted(int(y) for y in years)


def coverage_text(stops: pd.DataFrame) -> str:
    dates = pd.to_datetime(stops["start_date"]).dropna()
    if dates.empty:
        return "No dated records."
    days = dates.dt.normalize().nunique()
    return (
        f"The dataset covers {days} journey date(s), {dates.min():%d %b %Y} to {dates.max():%d %b %Y}. "
        "Yearly or seasonal patterns cannot be drawn from this."
    )


def train_station_history(stops: pd.DataFrame, train_number: str, year: int | None = None) -> pd.DataFrame:
    """Observed delay at every scheduled station for each journey of ``train_number``."""
    t = stops[(stops["train_number"] == str(train_number)) & stops["route_pos"].notna()].copy()
    if year is not None:
        t = t[pd.to_datetime(t["start_date"]).dt.year == int(year)]
    if t.empty:
        return pd.DataFrame(columns=["start_date", "route_pos", "station_code", "station_name", "stop_label", "observed_delay"])
    origin = t["is_origin"].astype(bool)
    t["observed_delay"] = np.where(origin, t["departure_delay_min"], t["arrival_delay_min"])
    name = t["station_name"] if "station_name" in t.columns else t["station_code"]
    t["station_name"] = name.where(name.notna(), t["station_code"])
    # A station can occur more than once in a circular/loop route. Give each
    # visit its own chart key so a date's history never has duplicate index labels.
    if "station_visit_no" in t.columns:
        visit = pd.to_numeric(t["station_visit_no"], errors="coerce").fillna(1).astype(int)
    else:
        visit = t.groupby(["start_date", "station_code"], sort=False).cumcount() + 1
    t["stop_label"] = t["station_code"].astype(str)
    repeated = visit > 1
    t.loc[repeated, "stop_label"] = (
        t.loc[repeated, "station_code"].astype(str)
        + " (visit "
        + visit.loc[repeated].astype(str)
        + ")"
    )
    return t[["start_date", "route_pos", "station_code", "station_name", "stop_label", "observed_delay", "status"]].sort_values(
        ["start_date", "route_pos"]
    ).reset_index(drop=True)


def station_order(history: pd.DataFrame) -> list[str]:
    """Station labels in running order, taken from the journey with the most stops."""
    if history.empty:
        return []
    counts = history.groupby("start_date").size()
    best = counts.idxmax()
    base = history[history["start_date"] == best].sort_values("route_pos")["stop_label"].tolist()
    seen = list(dict.fromkeys(base))
    for label in history.sort_values(["start_date", "route_pos"])["stop_label"]:
        if label not in seen:
            seen.append(label)
    return seen


def station_summary(history: pd.DataFrame) -> pd.DataFrame:
    """Average delay per station across the recorded journey dates (with the number of records)."""
    if history.empty:
        return pd.DataFrame(columns=["station", "records", "journey_dates", "mean_delay", "median_delay", "min_delay", "max_delay"])
    order = station_order(history)
    grouped = history.dropna(subset=["observed_delay"]).groupby("stop_label")["observed_delay"]
    summary = pd.DataFrame({
        "records": grouped.size(),
        "mean_delay": grouped.mean(),
        "median_delay": grouped.median(),
        "min_delay": grouped.min(),
        "max_delay": grouped.max(),
    })
    dates = history.dropna(subset=["observed_delay"]).groupby("stop_label")["start_date"].nunique()
    summary["journey_dates"] = dates
    summary = summary.reindex([s for s in order if s in summary.index]).reset_index().rename(columns={"stop_label": "station"})
    return summary[["station", "records", "journey_dates", "mean_delay", "median_delay", "min_delay", "max_delay"]]
