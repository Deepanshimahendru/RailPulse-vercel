"""Train catalogue, search and journey lookup over the historical stop table."""
from __future__ import annotations

import pandas as pd

from src import feature_engineering as fe
from src.analytics import delay_analysis
from src.utils import config


def ensure_clean_data():
    """Create data/processed/railway_clean.parquet from the raw file when it is missing."""
    if config.CLEAN_RAILWAY_FILE.exists():
        return False
    if not config.RAW_RAILWAY_FILE.exists():
        raise FileNotFoundError(
            f"Neither {config.CLEAN_RAILWAY_FILE.name} nor the raw file {config.RAW_RAILWAY_FILE.name} was found."
        )
    from src import data_preprocessing
    data_preprocessing.run()
    return True


def load_historical():
    """Load everything the app needs from the historical data.

    Returns a dict: ``stops``, ``catalog``, ``profile``, ``build_report``, ``history_days``.
    """
    ensure_clean_data()
    stops, report = fe.load_stop_features()
    return {
        "stops": stops,
        "catalog": build_catalog(stops),
        "profile": delay_analysis.station_delay_profile(stops),
        "build_report": report,
        "history_days": int(pd.to_datetime(stops["start_date"]).nunique()),
    }


def _mode(series: pd.Series):
    series = series.dropna()
    return series.mode().iloc[0] if len(series) else None


def build_catalog(stops: pd.DataFrame) -> pd.DataFrame:
    """One row per train: number, name, category, journeys and date span."""
    grouped = stops.groupby("train_number", sort=True)
    catalog = pd.DataFrame({
        "train_name": grouped["train_name"].agg(_mode),
        "category": grouped["category"].agg(_mode),
        "journeys": grouped["start_date"].nunique(),
        "first_date": grouped["start_date"].min(),
        "last_date": grouped["start_date"].max(),
        "max_stations": grouped["seq"].size() // grouped["start_date"].nunique(),
    }).reset_index()
    catalog["train_name"] = catalog["train_name"].fillna("")
    catalog["label"] = catalog.apply(
        lambda r: f"{r['train_number']} - {r['train_name']}" if r["train_name"] else str(r["train_number"]), axis=1
    )
    return catalog


def search_catalog(catalog: pd.DataFrame, query: str) -> pd.DataFrame:
    """Case-insensitive search by train number or name."""
    query = (query or "").strip().lower()
    if not query:
        return catalog
    mask = (
        catalog["train_number"].astype(str).str.lower().str.contains(query, regex=False)
        | catalog["train_name"].astype(str).str.lower().str.contains(query, regex=False)
    )
    return catalog[mask]


def journey_dates(stops: pd.DataFrame, train_number: str) -> list:
    dates = stops.loc[stops["train_number"] == str(train_number), "start_date"].dropna().unique()
    return sorted(dates)



def get_journey(stops: pd.DataFrame, train_number: str, start_date) -> pd.DataFrame:
    train_mask = stops["train_number"].astype(str).str.strip() == str(train_number).strip()

    date_values = pd.to_datetime(stops["start_date"], errors="coerce").dt.normalize()
    target_date = pd.Timestamp(start_date).normalize()

    journey = stops[train_mask & (date_values == target_date)]

    return journey.sort_values("seq", kind="mergesort").reset_index(drop=True)



def journey_title(journey: pd.DataFrame) -> str:
    if journey.empty:
        return ""
    names = journey["train_name"].dropna()
    return str(names.iloc[0]) if len(names) else str(journey["train_number"].iloc[0])
