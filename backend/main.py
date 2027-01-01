
"""FastAPI adapter for RailPulse historical analytics and operational predictions."""

import sys
import json
import os
from pathlib import Path
from datetime import date, datetime, timedelta
from functools import lru_cache
from typing import Optional
from zoneinfo import ZoneInfo

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.admin_uploads import (
    router as admin_router,
    register_data_refresh_callback,
    get_supabase,
    validate_timetable,
    normalize_train_number,
)
from backend import historical_store as hs
from src.services import train_service, route_service, prediction_service as ps
from src import feature_engineering as fe
from src.utils.features import build_pair_frame

INDIA_TZ = ZoneInfo("Asia/Kolkata")

app = FastAPI(
    title="RailPulse API",
    version="1.0.0",
    description="RailPulse historical analytics and operational delay prediction API",
)

app.include_router(admin_router)

origins = [x.strip() for x in os.getenv("CORS_ORIGINS", "*").split(",")]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------
# Lightweight historical data access
# ---------------------------------------------------------------------

@lru_cache(maxsize=1)
def data():
    """Load compact metadata and station profiles."""
    try:
        print("RailPulse: starting metadata", flush=True)
        metadata = hs.metadata()
        print("RailPulse: metadata completed", flush=True)

        print("RailPulse: starting station profile", flush=True)
        station_profile = hs.profile()
        print("RailPulse: station profile completed", flush=True)

        if metadata["trains_count"] == 0:
            raise RuntimeError("Historical dataset contains no train records.")

        return {
            "metadata": metadata,
            "profile": station_profile,
            "history_days": metadata["history_days"],
        }

    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"RailPulse historical data could not be loaded: {exc}",
        )


@lru_cache(maxsize=1)
def bundle():
    try:
        return ps.load_bundle(
            model_path=ROOT / "models" / "railpulse_simulated_model.pkl",
            metadata_path=ROOT / "models" / "railpulse_simulated_metadata.json",
        )
    except Exception as exc:
        import traceback
        traceback.print_exc()
        raise HTTPException(
            status_code=503,
            detail=f"Prediction model could not be loaded: {exc}",
        )


def refresh_all():
    """Refresh historical caches and the model bundle after admin changes."""
    hs.refresh()
    data.cache_clear()
    bundle.cache_clear()
    reports_cache.cache_clear()


register_data_refresh_callback(refresh_all)


# ---------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------

def safe(value):
    if isinstance(value, (list, dict)):
        return value

    if pd.isna(value):
        return None

    if hasattr(value, "isoformat"):
        return value.isoformat()

    if hasattr(value, "item"):
        return value.item()

    return value


def records(frame):
    return [
        {key: safe(value) for key, value in row.items()}
        for row in frame.to_dict(orient="records")
    ]


def _clock_datetime(journey_day: date, clock_value, day_offset):
    """Convert timetable HH:MM and day offset into an India-time timestamp."""
    if pd.isna(clock_value) or str(clock_value).strip() == "":
        return pd.NaT

    clock = datetime.strptime(
        str(clock_value).strip(), "%H:%M"
    ).time()

    actual_day = journey_day + timedelta(days=int(day_offset))

    return pd.Timestamp(
        datetime.combine(actual_day, clock, tzinfo=INDIA_TZ)
    )


def _mode_or_default(series, default="Unknown"):
    values = series.dropna()
    return values.mode().iloc[0] if not values.empty else default


def _normal_station(value):
    return str(value).strip().upper()


# ---------------------------------------------------------------------
# Operational timetable feature construction
# ---------------------------------------------------------------------

def _build_operational_stops(
    timetable_frame,
    reports,
    train_number,
    journey_day,
    historical_metadata,
):
    """Build model-compatible stops from an approved timetable and reports."""

    frame = timetable_frame.copy()

    frame["train_number"] = frame["train_number"].apply(
        normalize_train_number
    )

    normalized_number = normalize_train_number(train_number)

    frame = frame[
        frame["train_number"] == normalized_number
    ].copy()

    if frame.empty:
        raise HTTPException(
            404,
            "Train not found in this approved timetable.",
        )

    frame["seq"] = pd.to_numeric(
        frame["seq"], errors="raise"
    ).astype(int)

    frame["day_offset"] = pd.to_numeric(
        frame["day_offset"], errors="raise"
    ).astype(int)

    frame = frame.sort_values(
        "seq", kind="mergesort"
    ).reset_index(drop=True)

    # Lightweight metadata replaces the previous full historical DataFrame.
    state_by_station = historical_metadata["state_by_station"]
    category_by_train = historical_metadata["category_by_train"]
    rush_by_station_hour = historical_metadata["rush_by_station_hour"]

    category = category_by_train.get(
        normalized_number, "Unknown"
    )

    latest_by_station = {}

    for report in reports:
        code = _normal_station(report.get("station_code", ""))

        if code and code not in latest_by_station:
            latest_by_station[code] = report

    rows = []

    for position, stop in frame.iterrows():
        code = _normal_station(stop["station_code"])

        scheduled_arrival = _clock_datetime(
            journey_day,
            stop["scheduled_arrival"],
            stop["day_offset"],
        )

        scheduled_departure = _clock_datetime(
            journey_day,
            stop["scheduled_departure"],
            stop["day_offset"],
        )

        report = latest_by_station.get(code)

        actual_arrival = pd.NaT
        arrival_delay = float("nan")

        if report:
            actual_arrival = pd.to_datetime(
                report["actual_arrival"], utc=True
            ).tz_convert(INDIA_TZ)

            if report.get("delay_minutes") is not None:
                arrival_delay = float(report["delay_minutes"])

            elif pd.notna(scheduled_arrival):
                arrival_delay = (
                    actual_arrival - scheduled_arrival
                ).total_seconds() / 60.0

        rush_hour = 0

        if pd.notna(scheduled_arrival):
            rush_hour = rush_by_station_hour.get(
                (code, int(scheduled_arrival.hour)), 0
            )

        rows.append({
            "train_number": normalized_number,
            "train_name": str(stop["train_name"]),
            "start_date": pd.Timestamp(journey_day),
            "category": category,
            "status": "operational",
            "seq": int(stop["seq"]),
            "route_pos": int(position),
            "station_code": code,
            "station_name": str(stop["station_name"]),
            "state": state_by_station.get(code, "Unknown"),
            "scheduled_arrival": scheduled_arrival,
            "scheduled_departure": scheduled_departure,
            "actual_arrival": actual_arrival,
            "actual_departure": pd.NaT,
            "arrival_delay_min": arrival_delay,
            "departure_delay_min": float("nan"),
            "is_origin": position == 0,
            "is_destination": position == len(frame) - 1,
            "rush_hour_flag": rush_hour,
            "weekend_flag": int(journey_day.weekday() >= 5),
            "holiday_flag": 0,

            # Live forecast is not connected yet.
            "temperature": float("nan"),
            "humidity": float("nan"),
            "precipitation": float("nan"),
            "wind_speed": float("nan"),
            "arr_temperature": float("nan"),
            "arr_humidity": float("nan"),
            "arr_precipitation": float("nan"),
            "arr_wind_speed": float("nan"),
        })

    return (
        pd.DataFrame(rows)
        .sort_values("route_pos")
        .reset_index(drop=True)
    )


# ---------------------------------------------------------------------
# Reports: aggregate one Parquet batch at a time
# ---------------------------------------------------------------------

@lru_cache(maxsize=1)
def reports_cache():
    """Build report aggregates without loading all historical rows together."""

    category_totals = {}
    station_totals = {}
    sample_size = 0

    for frame in hs._iter_frames():

        required = {
            "route_pos",
            "is_origin",
            "arrival_delay_min",
            "category",
            "station_code",
            "station_name",
        }

        if not required.issubset(frame.columns):
            continue

        valid = frame[
            frame["route_pos"].notna()
            & ~frame["is_origin"].fillna(False).astype(bool)
            & frame["arrival_delay_min"].notna()
        ]

        if valid.empty:
            continue

        valid = valid.copy()

        valid["arrival_delay_min"] = pd.to_numeric(
            valid["arrival_delay_min"], errors="coerce"
        )

        valid = valid.dropna(subset=["arrival_delay_min"])

        sample_size += len(valid)

        for category, group in valid.groupby(
            "category", dropna=False
        ):
            key = str(category) if pd.notna(category) else "Unknown"

            bucket = category_totals.setdefault(
                key, [0.0, 0]
            )

            bucket[0] += float(group["arrival_delay_min"].sum())
            bucket[1] += len(group)

        grouped = valid.groupby(
            ["station_code", "station_name"],
            dropna=False,
        )["arrival_delay_min"].agg(["sum", "count"])

        for (code, name), row in grouped.iterrows():
            key = (
                str(code) if pd.notna(code) else "Unknown",
                str(name) if pd.notna(name) else "Unknown",
            )

            bucket = station_totals.setdefault(
                key, [0.0, 0]
            )

            bucket[0] += float(row["sum"])
            bucket[1] += int(row["count"])

        del frame

    category_rows = [
        {
            "category": category,
            "average_delay_min": total / count,
        }
        for category, (total, count) in category_totals.items()
        if count
    ]

    station_rows = [
        {
            "station_code": code,
            "station_name": name,
            "average_delay_min": total / count,
            "recorded_arrivals": count,
        }
        for (code, name), (total, count) in station_totals.items()
        if count >= 5
    ]

    category_rows.sort(
        key=lambda row: row["average_delay_min"],
        reverse=True,
    )

    station_rows.sort(
        key=lambda row: row["average_delay_min"],
        reverse=True,
    )

    return {
        "category": category_rows,
        "stations": station_rows[:12],
        "sample_size": sample_size,
    }


# ---------------------------------------------------------------------
# API endpoints
# ---------------------------------------------------------------------

@app.get("/health")
def health():
    return {
        "status": "ok",
        "service": "RailPulse API",
    }


    metadata = hs.metadata()

    return {
        "trains": metadata["trains_count"],
        "journeys": metadata["journeys_count"],
        "stations": metadata["stations_count"],
        "from_date": (
            metadata["from_date"].isoformat()
            if metadata["from_date"] else None
        ),
        "to_date": (
            metadata["to_date"].isoformat()
            if metadata["to_date"] else None
        ),
        "mode": "Simulated historical demonstration data",
    }
@app.get("/api/overview")
def overview():
    metadata = hs.metadata()
    return {
        "trains": metadata["trains_count"],
        "journeys": metadata["journeys_count"],
        "stations": metadata["stations_count"],
        "from_date": (
            metadata["from_date"].isoformat()
            if metadata["from_date"] else None
        ),
        "to_date": (
            metadata["to_date"].isoformat()
            if metadata["to_date"] else None
        ),
        "mode": "Simulated historical demonstration data",
    }

@app.get("/api/trains")
def trains(
    q: str = Query(default="", max_length=80),
    limit: int = Query(default=20, ge=1, le=100),
):
    metadata = hs.metadata()

    catalog = train_service.search_catalog(
        metadata["catalog"], q
    ).head(limit)

    return records(
        catalog[
            ["train_number", "train_name", "category", "label"]
        ]
    )
@app.get("/api/trains/{train_number}/dates")
def dates(train_number: str):
    metadata = data()["metadata"]

    number = normalize_train_number(train_number)

    available = metadata["dates_by_train"].get(number, set())

    if not available:
        raise HTTPException(
            404,
            "No historical journeys found for this train.",
        )

    return [
        day.isoformat()
        for day in sorted(available)
    ]


@app.get("/api/trains/{train_number}/availability")
def train_availability(train_number: str):
    """Return historical dates and approved operational dates."""

    metadata = data()["metadata"]

    normalized = normalize_train_number(train_number)

    historical = [
        day.isoformat()
        for day in sorted(
            metadata["dates_by_train"].get(normalized, set())
        )
    ]

    operational_dates = set()
    timetable_by_date = {}

    try:
        client = get_supabase()
        bucket = os.getenv(
            "SUPABASE_BUCKET", "railpulse-datasets"
        )

        timetable_rows = (
            client.table("railpulse_timetables")
            .select("id, storage_path, status")
            .eq("status", "approved")
            .execute()
        ).data or []

        for timetable in timetable_rows:
            try:
                content = client.storage.from_(bucket).download(
                    timetable["storage_path"]
                )

                frame = validate_timetable(content)

                numbers = frame["train_number"].apply(
                    normalize_train_number
                )

                if not numbers.eq(normalized).any():
                    continue

                reports = (
                    client.table("railpulse_station_arrivals")
                    .select("journey_date")
                    .eq("timetable_id", timetable["id"])
                    .eq("train_number", normalized)
                    .execute()
                ).data or []

                for report in reports:
                    day = str(
                        report.get("journey_date", "")
                    )[:10]

                    if day:
                        operational_dates.add(day)
                        timetable_by_date[day] = timetable["id"]

            except Exception:
                continue

    except Exception:
        # Historical search remains available without Supabase.
        pass
    holiday_calendar = fe.load_holiday_calendar()
    holiday_dates = {}

    if holiday_calendar is not None and not holiday_calendar.empty:
        for _, row in holiday_calendar.iterrows():
            day = str(row["date"])[:10]
            holiday_dates[day] = str(row["holiday_name"])
    all_dates = sorted(
        set(historical) | operational_dates
    )

    return {
        "dates": all_dates,
        "historical_dates": sorted(set(historical)),
        "operational_dates": sorted(operational_dates),
        "timetable_by_date": timetable_by_date,
                "holiday_dates": holiday_dates,
    }


@app.get("/api/trains/{train_number}/journey")
def journey(train_number: str, journey_date: date):
    j = hs.get_journey(train_number, journey_date)

    if j.empty:
        raise HTTPException(
            404,
            "No journey found for this train and date.",
        )

    day = pd.Timestamp(journey_date)

    route = route_service.build_route_table(j)
    summary = route_service.route_summary(route)

    columns = [
        "seq",
        "route_pos",
        "station_code",
        "station_name",
        "role",
        "scheduled_arrival",
        "scheduled_departure",
        "actual_arrival",
        "actual_departure",
        "observed_delay",
        "recorded",
        "stop_label",
    ]

    keep = [
        column for column in columns
        if column in route.columns
    ]

    return {
        "train_number": normalize_train_number(train_number),
        "train_name": train_service.journey_title(j),
        "journey_date": day.date().isoformat(),
        "summary": summary,
        "route": records(route[keep]),
    }


@app.get("/api/trains/{train_number}/prediction")
def prediction(
    train_number: str,
    journey_date: date,
    as_of_pos: Optional[int] = None,
):
    """Historical replay endpoint, separate from operational prediction."""

    d = data()

    j = hs.get_journey(train_number, journey_date)

    if j.empty:
        raise HTTPException(
            404,
            "No journey found for this train and date.",
        )

    result = ps.predict_journey(
        j,
        bundle(),
        as_of_pos=as_of_pos,
        source="historical_replay",
        weather_source="archive_observed",
        station_profile=d["profile"],
        history_days=d["history_days"],
        include_hindsight=True,
    )

    if result.status != "ok":
        return {
            "status": "unavailable",
            "reason": result.reason,
        }

    columns = [

        "station_name",
        "station_code",
        "scheduled_arrival",
        "predicted_arrival",
        "predicted_delay_min",
        "has_alert",
        "alerts",
        "recorded_actual_delay_min",
                "temperature",
        "humidity",
        "precipitation",
        "wind_speed",
        "arr_temperature",
        "arr_humidity",
        "arr_precipitation",
        "arr_wind_speed"
    ]

    return {
        "status": "ok",
        "as_of": result.as_of,
        "notes": result.notes,
        "upcoming": records(
            result.upcoming[
                [
                    column for column in columns
                    if column in result.upcoming.columns
                ]
            ]
        ),
    }


@app.get("/api/operational/trains/{train_number}/prediction")
def operational_prediction(
    train_number: str,
    journey_date: date,
    timetable_id: str,
):
    """Predict delay using an approved timetable and latest station reports."""

    client = get_supabase()

    bucket = os.getenv(
        "SUPABASE_BUCKET", "railpulse-datasets"
    )

    timetable_result = (
        client.table("railpulse_timetables")
        .select("id, storage_path, status")
        .eq("id", timetable_id)
        .limit(1)
        .execute()
    )

    if not timetable_result.data:
        raise HTTPException(404, "Timetable not found.")

    timetable = timetable_result.data[0]

    if timetable.get("status") != "approved":
        raise HTTPException(
            403,
            "This timetable is not approved.",
        )

    normalized = normalize_train_number(train_number)

    try:
        content = client.storage.from_(bucket).download(
            timetable["storage_path"]
        )

        timetable_frame = validate_timetable(content)

        report_result = (
            client.table("railpulse_station_arrivals")
            .select(
                "station_code, actual_arrival, delay_minutes, created_at"
            )
            .eq("timetable_id", timetable_id)
            .eq("train_number", normalized)
            .eq("journey_date", journey_date.isoformat())
            .order("created_at", desc=True)
            .execute()
        )

    except HTTPException:
        raise

    except Exception as exc:
        raise HTTPException(
            503,
            f"Could not load operational timetable or reports: {exc}",
        )

    if not report_result.data:
        raise HTTPException(
            409,
            "No station arrival has been reported for this train and date yet.",
        )

    # Keep only the newest report for each station.
    latest = []
    seen = set()

    for item in report_result.data:
        key = _normal_station(item.get("station_code", ""))

        if key not in seen:
            seen.add(key)
            latest.append(item)

    d = data()

    operational_stops = _build_operational_stops(
        timetable_frame,
        latest,
        train_number,
        journey_date,
        d["metadata"],
    )

    try:
        pairs = build_pair_frame(operational_stops)

    except Exception as exc:
        raise HTTPException(
            422,
            f"Could not prepare operational model features: {exc}",
        )

    observed = pairs[pairs["current_delay_observed"]]

    if observed.empty:
        raise HTTPException(
            409,
            "No usable station arrival report was found.",
        )

    as_of_pos = int(observed["_pos"].max())

    result = ps.predict_journey(
        operational_stops,
        bundle(),
        as_of_pos=as_of_pos,
        source="operational",
        weather_source="forecast_unavailable_missing_values",
        station_profile=d["profile"],
        history_days=d["history_days"],
        include_hindsight=False,
    )

    if result.status != "ok":
        return {
            "status": "unavailable",
            "reason": result.reason,
            "latest_reported_station": str(
                observed.iloc[-1].get("station_code")
            ),
        }

    columns = [
        "station_name",
        "station_code",
        "scheduled_arrival",
        "predicted_arrival",
        "predicted_delay_min",
        "has_alert",
        "alerts",
    ]

    return {
        "status": "ok",
        "mode": "operational_demonstration",
        "train_number": normalized,
        "journey_date": journey_date.isoformat(),
        "as_of": result.as_of,
        "latest_reported_station": str(
            observed.iloc[-1].get("station_code")
        ),
        "latest_reported_delay_min": float(
            observed.iloc[-1]["current_station_delay"]
        ),
        "weather_note": (
            "Live weather forecast is not connected; weather inputs "
            "are missing and model sentinel values are used."
        ),
        "notes": result.notes,
        "upcoming": records(
            result.upcoming[
                [
                    column for column in columns
                    if column in result.upcoming.columns
                ]
            ]
        ),
    }


@app.get("/api/reports")
def reports():
    try:
        return reports_cache()

    except Exception as exc:
        raise HTTPException(
            503,
            f"Could not build historical reports: {exc}",
        )


@app.get("/api/model-info")
def model_info():
    metadata_path = (
        ROOT / "models" / "railpulse_simulated_metadata.json"
    )

    if not metadata_path.exists():
        raise HTTPException(
            404,
            detail="Simulated model metadata not found",
        )

    try:
        metadata = json.loads(
            metadata_path.read_text(encoding="utf-8")
        )

        return {
            "model_version": metadata.get("model_version"),
            "dataset_type": metadata.get("dataset_type"),
            "trained_at": metadata.get("trained_at"),
            "algorithm": metadata.get("algorithm"),
            "training": metadata.get("training"),
            "testing": metadata.get("testing"),
            "limitations": metadata.get("limitations"),
        }

    except Exception as exc:
        raise HTTPException(
            500,
            f"Could not read model metadata: {exc}",
        )
