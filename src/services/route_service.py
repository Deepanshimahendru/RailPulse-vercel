"""Route table for one journey: scheduled vs actual, role of each stop, readable labels."""
from __future__ import annotations

import numpy as np
import pandas as pd


def build_route_table(journey: pd.DataFrame) -> pd.DataFrame:
    """One row per stop in running order, with unique chart labels (repeated stations are numbered)."""
    r = journey.sort_values("seq", kind="mergesort").reset_index(drop=True).copy()
    name = r["station_name"] if "station_name" in r.columns else r["station_code"]
    r["station_name"] = name.where(name.notna(), r["station_code"])
    origin = r["is_origin"].astype(bool)
    destination = r["is_destination"].astype(bool)
    unscheduled = r["is_unscheduled_stop"].astype(bool) if "is_unscheduled_stop" in r.columns else r["route_pos"].isna()
    r["role"] = np.select(
        [unscheduled, origin & destination, origin, destination],
        ["Unscheduled stop", "Origin and destination", "Origin", "Destination"],
        default="Intermediate",
    )
    r["observed_delay"] = np.where(origin, r["departure_delay_min"], r["arrival_delay_min"])
    r["recorded"] = pd.notna(r["observed_delay"])
    visit = r["station_visit_no"] if "station_visit_no" in r.columns else 1
    repeated = r["station_repeated_in_journey"].astype(bool) if "station_repeated_in_journey" in r.columns else False
    r["stop_label"] = np.where(
        repeated,
        r["station_code"].astype(str) + " (visit " + pd.Series(visit).astype(str) + ")",
        r["station_code"].astype(str),
    )
    r["display_name"] = r["station_name"].astype(str) + " (" + r["station_code"].astype(str) + ")"
    return r


def route_summary(route: pd.DataFrame) -> dict:
    scheduled = route[route["role"] != "Unscheduled stop"]
    recorded = scheduled[scheduled["recorded"]]
    delays = recorded["observed_delay"]
    return {
        "stations": int(len(scheduled)),
        "recorded_stations": int(len(recorded)),
        "unrecorded_stations": int(len(scheduled) - len(recorded)),
        "max_delay_min": float(delays.max()) if len(delays) else None,
        "mean_delay_min": float(delays.mean()) if len(delays) else None,
        "status": str(route["status"].iloc[0]) if "status" in route.columns and len(route) else "",
        "origin": route.loc[route["role"].isin(["Origin", "Origin and destination"]), "display_name"].head(1).tolist(),
        "destination": route.loc[route["role"].isin(["Destination", "Origin and destination"]), "display_name"].tail(1).tolist(),
    }
