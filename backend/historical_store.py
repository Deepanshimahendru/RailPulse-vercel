
"""Memory-conscious historical data access for RailPulse."""
from __future__ import annotations

import io
import os
from functools import lru_cache
from pathlib import Path
from threading import Lock

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pickle
from backend.admin_uploads import get_supabase
from src import feature_engineering as fe
from src.analytics.delay_analysis import station_delay_profile
from src.services import train_service
from src.utils import config


ROOT = Path(__file__).resolve().parents[1]
LOCAL_FILE = (
    ROOT / "data" / "simulated" / "processed"
    / "simulated_train_stops.parquet"
)
BUCKET = os.getenv("SUPABASE_BUCKET", "railpulse-datasets")
FOLDER = "historical_train_stops"
BATCH_SIZE = 100_000
CACHE_DIR = ROOT / "data" / "historical_cache"
METADATA_CACHE = CACHE_DIR / "metadata.pkl"
PROFILE_CACHE = CACHE_DIR / "profile.pkl"
_METADATA_LOCK = Lock()


def _objects():
    """Return local source or sorted Supabase object paths."""
    if LOCAL_FILE.exists():
        return [("local", str(LOCAL_FILE))]

    storage = get_supabase().storage.from_(BUCKET)
    names = []
    offset = 0

    while True:
        page = storage.list(FOLDER, {"limit": 100, "offset": offset})
        if not page:
            break

        names.extend(
            f"{FOLDER}/{item['name']}"
            for item in page
            if item.get("name", "").endswith(".parquet")
        )
        offset += len(page)

        if len(page) < 100:
            break

    if not names:
        raise RuntimeError("No historical Parquet files found.")

    return [("supabase", name) for name in sorted(names)]


def _iter_frames():
    """Yield bounded-size DataFrames; never concatenate the full dataset."""
    for source, path in _objects():
        if source == "local":
            parquet = pq.ParquetFile(path)
        else:
            content = get_supabase().storage.from_(BUCKET).download(path)
            parquet = pq.ParquetFile(io.BytesIO(content))

        for batch in parquet.iter_batches(batch_size=BATCH_SIZE):
            yield batch.to_pandas()


def _clean_date(series):
    return pd.to_datetime(series, errors="coerce").dt.date


def _mapping_and_holidays():
    mapping = (
        fe.load_station_mapping()
        if config.STATION_STATE_FILE.exists()
        else None
    )
    holiday = (
        fe.load_holiday_calendar()
        if config.HOLIDAY_CALENDAR_FILE.exists()
        else None
    )
    return mapping, holiday


def _build_metadata():
    """Build compact train and station metadata by scanning Parquet chunks."""
    from collections import Counter, defaultdict

    trains = defaultdict(lambda: {
        "dates": set(),
        "names": Counter(),
        "categories": Counter(),
        "max_stations": 0,
    })

    journey_keys = set()
    stations = set()
    all_dates = set()

    for frame in _iter_frames():
        required = {
            "train_number", "train_name", "category",
            "start_date", "station_code", "seq",
        }
        if not required.issubset(frame.columns):
            continue

        frame["start_date"] = _clean_date(frame["start_date"])
        valid = frame.dropna(subset=["train_number", "start_date"])

        for number, group in valid.groupby("train_number", sort=False):
            number = str(number).strip()
            item = trains[number]

            item["dates"].update(group["start_date"].unique())

            names = group["train_name"].dropna().astype(str).value_counts()
            item["names"].update(names.to_dict())

            categories = group["category"].dropna().astype(str).value_counts()
            item["categories"].update(categories.to_dict())

            journey_sizes = group.groupby("start_date", sort=False)["seq"].count()
            if not journey_sizes.empty:
                item["max_stations"] = max(
                    item["max_stations"],
                    int(journey_sizes.max()),
                )

        journey_keys.update(
            zip(valid["train_number"].astype(str), valid["start_date"])
        )
        all_dates.update(valid["start_date"].unique())

        stations.update(
            valid["station_code"].dropna().astype(str).str.strip().str.upper()
        )

        del frame

    catalog_rows = []
    dates_by_train = {}
    category_by_train = {}

    for number, item in trains.items():
        days = item["dates"]
        if not days:
            continue

        name = item["names"].most_common(1)[0][0] if item["names"] else ""
        category = (
            item["categories"].most_common(1)[0][0]
            if item["categories"] else "Unknown"
        )

        dates_by_train[number] = days
        category_by_train[number] = category

        catalog_rows.append({
            "train_number": number,
            "train_name": name,
            "category": category,
            "journeys": len(days),
            "first_date": str(min(days)),
            "last_date": str(max(days)),
            "max_stations": item["max_stations"],
            "label": f"{number} - {name}" if name else number,
        })

    catalog = pd.DataFrame(catalog_rows)

    if not catalog.empty:
        catalog = catalog.sort_values(
            "train_number"
        ).reset_index(drop=True)

    state_by_station = {}
    mapping, _ = _mapping_and_holidays()

    if mapping is not None and not mapping.empty:
        state_column = next(
            (c for c in ("state", "state_name", "State")
             if c in mapping.columns),
            None,
        )
        if state_column:
            state_by_station = dict(zip(
                mapping["station_code"].astype(str).str.strip().str.upper(),
                mapping[state_column].fillna("Unknown").astype(str),
            ))

    return {
        "catalog": catalog,
        "dates_by_train": dates_by_train,
        "state_by_station": state_by_station,
        "category_by_train": category_by_train,
        "rush_by_station_hour": {},
        "trains_count": len(trains),
        "journeys_count": len(journey_keys),
        "stations_count": len(stations),
        "from_date": min(all_dates) if all_dates else None,
        "to_date": max(all_dates) if all_dates else None,
        "history_days": len(all_dates),
        "rows_scanned": sum(
            len(item["dates"]) for item in trains.values()
        ),
    }


def _profile_from_chunks():
    """Build station delay profiles incrementally from historical chunks."""
    from src.analytics.delay_analysis import HIGH_MEDIAN_FLOOR_MIN

    delays_by_station = {}
    days_by_station = {}

    for frame in _iter_frames():
        required = {
            "route_pos", "is_origin", "arrival_delay_min",
            "station_code", "start_date",
        }
        if not required.issubset(frame.columns):
            continue

        frame["_profile_day"] = _clean_date(frame["start_date"])

        mask = (
            frame["route_pos"].notna()
            & ~frame["is_origin"].fillna(False).astype(bool)
            & frame["arrival_delay_min"].notna()
            & frame["station_code"].notna()
        )

        selected = frame.loc[
            mask, ["station_code", "arrival_delay_min", "_profile_day"]
        ]

        for code, group in selected.groupby("station_code"):
            code = str(code).strip().upper()

            values = pd.to_numeric(
                group["arrival_delay_min"], errors="coerce"
            ).dropna().to_numpy(dtype=np.float32)

            if len(values):
                delays_by_station.setdefault(code, []).append(values)
                days = group["_profile_day"].dropna().unique()
                days_by_station.setdefault(code, set()).update(days)

        del frame

    rows = []

    for code, chunks in delays_by_station.items():
        values = np.concatenate(chunks)
        rows.append({
            "station_code": code,
            "n_obs": len(values),
            "median_delay": float(np.median(values)),
            "mean_delay": float(np.mean(values)),
            "n_days": len(days_by_station.get(code, set())),
        })

    profile = pd.DataFrame(
        rows,
        columns=[
            "station_code", "n_obs", "median_delay",
            "mean_delay", "n_days",
        ],
    )

    if profile.empty:
        profile["high_delay"] = pd.Series(dtype=bool)
        return profile

    eligible = (
        profile["n_obs"] >= config.MIN_OBS_STATION_PROFILE
    )

    threshold = np.inf
    if eligible.any():
        threshold = max(
            float(
                profile.loc[eligible, "median_delay"].quantile(
                    config.STATION_HIGH_DELAY_QUANTILE
                )
            ),
            HIGH_MEDIAN_FLOOR_MIN,
        )

    profile["high_delay"] = (
        eligible & (profile["median_delay"] >= threshold)
    )

    return profile



def _load_or_build(path, builder):
    """Load persistent cache or build and save it once."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    if path.exists():
        try:
            with path.open("rb") as f:
                return pickle.load(f)
        except Exception:
            # Rebuild if the cache is corrupt or incompatible.
            path.unlink(missing_ok=True)

    result = builder()

    temp_path = path.with_suffix(".tmp")
    with temp_path.open("wb") as f:
        pickle.dump(result, f, protocol=pickle.HIGHEST_PROTOCOL)

    temp_path.replace(path)
    return result


@lru_cache(maxsize=1)
def _cached_metadata():
    try:
        return _load_or_build(METADATA_CACHE, _build_metadata)
    except Exception as exc:
        raise RuntimeError(
            f"Could not load historical metadata: {exc}"
        ) from exc


def metadata():
    """Return persistent, cached train metadata."""
    with _METADATA_LOCK:
        return _cached_metadata()


@lru_cache(maxsize=1)
def profile():
    """Return persistent, cached station delay profiles."""
    return _load_or_build(PROFILE_CACHE, _profile_from_chunks)


def get_journey(train_number: str, journey_date):
    """Load and feature-engineer only one train's requested journey."""
    number = str(train_number).strip()
    day = pd.Timestamp(journey_date).date()
    matches = []

    for frame in _iter_frames():
        frame_day = _clean_date(frame["start_date"])
        mask = (
            frame["train_number"].astype(str).str.strip().eq(number)
            & frame_day.eq(day)
        )
        if mask.any():
            matches.append(frame.loc[mask].copy())
        del frame

    if not matches:
        return pd.DataFrame()

    clean = pd.concat(matches, ignore_index=True)
    mapping, holiday = _mapping_and_holidays()

    weather_path = (
        ROOT / "data" / "simulated" / "processed"
        / "simulated_weather_hourly.parquet"
    )
    weather = (
        pd.read_parquet(weather_path)
        if weather_path.exists()
        else None
    )

    stops, _ = fe.build_stop_features(
        clean, weather, mapping, holiday
    )
    return stops.sort_values("route_pos").reset_index(drop=True)


def refresh():
    """Clear memory and persistent caches after dataset changes."""
    _cached_metadata.cache_clear()
    profile.cache_clear()

    METADATA_CACHE.unlink(missing_ok=True)
    PROFILE_CACHE.unlink(missing_ok=True)
