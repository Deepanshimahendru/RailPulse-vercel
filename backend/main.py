"""FastAPI adapter for the existing RailPulse Python services."""

import sys
import json
import os
import io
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
    load_approved_frames,
    register_data_refresh_callback,
    get_supabase,
    validate_timetable,
    normalize_train_number,
)
from src.services import train_service, route_service, prediction_service as ps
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


@lru_cache(maxsize=1)

@lru_cache(maxsize=1)
def data():
    try:
        clean_path = ROOT / "data" / "simulated" / "processed" / "simulated_train_stops.parquet"

        if clean_path.exists():
            clean = pd.read_parquet(clean_path)
        else:
            supabase = get_supabase()
            bucket = os.getenv("SUPABASE_BUCKET", "railpulse-datasets")
            folder = "historical_train_stops"

            storage = supabase.storage.from_(bucket)
            frames = []
            offset = 0

            while True:
                files = storage.list(
                    folder,
                    {"limit": 100, "offset": offset}
                )

                if not files:
                    break

                for file in files:
                    name = file.get("name", "")
                    if not name.endswith(".parquet"):
                        continue

                    object_path = f"{folder}/{name}"
                    response = storage.download(object_path)
                    frames.append(
                        pd.read_parquet(io.BytesIO(response))
                    )

                offset += len(files)

                if len(files) < 100:
                    break

            if not frames:
                raise ValueError(
                    "No historical Parquet files found in Supabase."
                )

            clean = pd.concat(frames, ignore_index=True)

        approved_frames = load_approved_frames()
        if approved_frames:
            clean = pd.concat([clean] + approved_frames, ignore_index=True)
            clean = clean.drop_duplicates().reset_index(drop=True)

        weather_path = ROOT / "data" / "simulated" / "processed" / "simulated_weather_hourly.parquet"
        weather = pd.read_parquet(weather_path) if weather_path.exists() else None

        mapping = (
            train_service.fe.load_station_mapping()
            if train_service.config.STATION_STATE_FILE.exists()
            else None
        )
        holiday = (
            train_service.fe.load_holiday_calendar()
            if train_service.config.HOLIDAY_CALENDAR_FILE.exists()
            else None
        )

        stops, report = train_service.fe.build_stop_features(
            clean, weather, mapping, holiday
        )

        return {
            "stops": stops,
            "catalog": train_service.build_catalog(stops),
            "profile": train_service.delay_analysis.station_delay_profile(stops),
            "build_report": report,
            "history_days": int(pd.to_datetime(stops["start_date"]).nunique()),
        }

    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"RailPulse data could not be loaded: {exc}"
        )

register_data_refresh_callback(data.cache_clear)


@lru_cache(maxsize=1)
def bundle():
    try:
        return ps.load_bundle(
            model_path=ROOT / "models" / "railpulse_simulated_model.pkl",
            metadata_path=ROOT / "models" / "railpulse_simulated_metadata.json",
        )
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Prediction model could not be loaded: {exc}")


def safe(v):
    if isinstance(v, (list, dict)):
        return v
    if pd.isna(v):
        return None
    if hasattr(v, "isoformat"):
        return v.isoformat()
    if hasattr(v, "item"):
        return v.item()
    return v


def records(frame):
    return [{k: safe(v) for k, v in row.items()} for row in frame.to_dict(orient="records")]


def _clock_datetime(journey_day: date, clock_value, day_offset) -> pd.Timestamp:
    """Convert timetable HH:MM + day_offset into an India-time timestamp."""
    if pd.isna(clock_value) or str(clock_value).strip() == "":
        return pd.NaT
    clock = datetime.strptime(str(clock_value).strip(), "%H:%M").time()
    actual_day = journey_day + timedelta(days=int(day_offset))
    return pd.Timestamp(datetime.combine(actual_day, clock, tzinfo=INDIA_TZ))


def _mode_or_default(series, default="Unknown"):
    values = series.dropna()
    return values.mode().iloc[0] if not values.empty else default


def _build_operational_stops(timetable_frame, reports, train_number, journey_day, historical_stops):
    """Adapt timetable + latest verified station arrivals to the model stop schema."""
    frame = timetable_frame.copy()
    frame["train_number"] = frame["train_number"].apply(normalize_train_number)
    frame = frame[frame["train_number"] == normalize_train_number(train_number)].copy()
    if frame.empty:
        raise HTTPException(404, "Train not found in this approved timetable.")

    frame["seq"] = pd.to_numeric(frame["seq"], errors="raise").astype(int)
    frame["day_offset"] = pd.to_numeric(frame["day_offset"], errors="raise").astype(int)
    frame = frame.sort_values("seq", kind="mergesort").reset_index(drop=True)

    # Historical data supplies stable station state and train category metadata.
    hist = historical_stops.copy()
    hist["station_code"] = hist["station_code"].astype(str).str.upper().str.strip()
    state_by_station = hist.groupby("station_code")["state"].agg(_mode_or_default).to_dict() if "state" in hist else {}
    train_hist = hist[hist["train_number"].astype(str).str.strip() == normalize_train_number(train_number)]
    category = _mode_or_default(train_hist["category"]) if "category" in train_hist else "Unknown"

    latest_by_station = {}
    for report in reports:
        code = str(report.get("station_code", "")).strip().upper()
        if code and code not in latest_by_station:
            latest_by_station[code] = report

    rows = []
    for position, stop in frame.iterrows():
        code = str(stop["station_code"]).strip().upper()
        scheduled_arrival = _clock_datetime(journey_day, stop["scheduled_arrival"], stop["day_offset"])
        scheduled_departure = _clock_datetime(journey_day, stop["scheduled_departure"], stop["day_offset"])
        report = latest_by_station.get(code)

        actual_arrival = pd.NaT
        arrival_delay = float("nan")
        if report:
            actual_arrival = pd.to_datetime(report["actual_arrival"], utc=True).tz_convert(INDIA_TZ)
            if report.get("delay_minutes") is not None:
                arrival_delay = float(report["delay_minutes"])
            elif pd.notna(scheduled_arrival):
                arrival_delay = (actual_arrival - scheduled_arrival).total_seconds() / 60.0

        # Reuse historical rush-hour classification where available; otherwise use 0.
        rush_hour = 0
        if "rush_hour_flag" in hist and pd.notna(scheduled_arrival):
            candidates = hist[
                (hist["station_code"].astype(str).str.upper().str.strip() == code)
                & (pd.to_datetime(hist["scheduled_arrival"], errors="coerce").dt.hour == scheduled_arrival.hour)
            ]
            if not candidates.empty:
                rush_hour = int(_mode_or_default(candidates["rush_hour_flag"], 0))

        rows.append({
            "train_number": normalize_train_number(train_number),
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
            # Operational weather forecasts are not connected yet. Missing values
            # are intentionally left missing and handled by the model's sentinel.
            "temperature": float("nan"),
            "humidity": float("nan"),
            "precipitation": float("nan"),
            "wind_speed": float("nan"),
            "arr_temperature": float("nan"),
            "arr_humidity": float("nan"),
            "arr_precipitation": float("nan"),
            "arr_wind_speed": float("nan"),
        })

    return pd.DataFrame(rows).sort_values("route_pos").reset_index(drop=True)


@app.get("/health")
def health():
    return {"status": "ok", "service": "RailPulse API"}


@app.get("/api/overview")
def overview():
    stops = data()["stops"]
    dates = pd.to_datetime(stops["start_date"])
    return {
        "trains": int(stops.train_number.nunique()),
        "journeys": int(stops[["train_number", "start_date"]].drop_duplicates().shape[0]),
        "stations": int(stops.station_code.nunique()),
        "from_date": dates.min().date().isoformat(),
        "to_date": dates.max().date().isoformat(),
        "mode": "Simulated historical demonstration data",
    }


@app.get("/api/trains")
def trains(q: str = Query(default="", max_length=80), limit: int = Query(default=20, ge=1, le=100)):
    catalog = train_service.search_catalog(data()["catalog"], q).head(limit)
    return records(catalog[["train_number", "train_name", "category", "label"]])


@app.get("/api/trains/{train_number}/dates")
def dates(train_number: str):
    vals = train_service.journey_dates(data()["stops"], train_number)
    if not vals:
        raise HTTPException(404, "No historical journeys found for this train.")
    return [pd.Timestamp(v).date().isoformat() for v in vals]


@app.get("/api/trains/{train_number}/availability")
def train_availability(train_number: str):
    """Return historical dates and operational dates backed by station reports."""
    d = data()
    historical = [
        pd.Timestamp(v).date().isoformat()
        for v in train_service.journey_dates(d["stops"], train_number)
    ]

    operational_dates = set()
    timetable_by_date = {}
    try:
        client = get_supabase()
        bucket = os.getenv("SUPABASE_BUCKET", "railpulse-datasets")
        timetable_rows = (
            client.table("railpulse_timetables")
            .select("id, storage_path, status")
            .eq("status", "approved")
            .execute()
        ).data or []

        normalized = normalize_train_number(train_number)
        for timetable in timetable_rows:
            try:
                content = client.storage.from_(bucket).download(timetable["storage_path"])
                frame = validate_timetable(content)
                numbers = frame["train_number"].apply(normalize_train_number)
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
                    day = str(report.get("journey_date", ""))[:10]
                    if day:
                        operational_dates.add(day)
                        timetable_by_date[day] = timetable["id"]
            except Exception:
                # One bad/old timetable must not prevent historical search.
                continue
    except HTTPException:
        # Supabase may not be configured in local historical-only mode.
        pass
    except Exception:
        pass

    all_dates = sorted(set(historical) | operational_dates)
    return {
        "dates": all_dates,
        "historical_dates": sorted(set(historical)),
        "operational_dates": sorted(operational_dates),
        "timetable_by_date": timetable_by_date,
    }


@app.get("/api/trains/{train_number}/journey")
def journey(train_number: str, journey_date: date):
    d = data()
    day = pd.Timestamp(journey_date)
    j = train_service.get_journey(d["stops"], train_number, day)
    if j.empty:
        raise HTTPException(404, "No journey found for this train and date.")
    route = route_service.build_route_table(j)
    summary = route_service.route_summary(route)
    cols = ["seq", "route_pos", "station_code", "station_name", "role", "scheduled_arrival", "scheduled_departure", "actual_arrival", "actual_departure", "observed_delay", "recorded", "stop_label"]
    keep = [c for c in cols if c in route.columns]
    return {
        "train_number": train_number,
        "train_name": train_service.journey_title(j),
        "journey_date": day.date().isoformat(),
        "summary": summary,
        "route": records(route[keep]),
    }


@app.get("/api/trains/{train_number}/prediction")
def prediction(train_number: str, journey_date: date, as_of_pos: Optional[int] = None):
    """Historical replay endpoint. Kept separate from operational prediction."""
    d = data()
    j = train_service.get_journey(d["stops"], train_number, pd.Timestamp(journey_date))
    if j.empty:
        raise HTTPException(404, "No journey found for this train and date.")
    result = ps.predict_journey(
        j, bundle(), as_of_pos=as_of_pos, source="historical_replay",
        weather_source="archive_observed", station_profile=d["profile"],
        history_days=d["history_days"], include_hindsight=True,
    )
    if result.status != "ok":
        return {"status": "unavailable", "reason": result.reason}
    cols = ["station_name", "station_code", "scheduled_arrival", "predicted_arrival", "predicted_delay_min", "has_alert", "alerts", "recorded_actual_delay_min"]
    return {
        "status": "ok", "as_of": result.as_of, "notes": result.notes,
        "upcoming": records(result.upcoming[[c for c in cols if c in result.upcoming.columns]]),
    }


@app.get("/api/operational/trains/{train_number}/prediction")
def operational_prediction(train_number: str, journey_date: date, timetable_id: str):
    """Predict upcoming delay from an approved timetable and latest station reports."""
    client = get_supabase()
    bucket = os.getenv("SUPABASE_BUCKET", "railpulse-datasets")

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
        raise HTTPException(403, "This timetable is not approved.")

    try:
        content = client.storage.from_(bucket).download(timetable["storage_path"])
        timetable_frame = validate_timetable(content)
        report_result = (
            client.table("railpulse_station_arrivals")
            .select("station_code, actual_arrival, delay_minutes, created_at")
            .eq("timetable_id", timetable_id)
            .eq("train_number", normalize_train_number(train_number))
            .eq("journey_date", journey_date.isoformat())
            .order("created_at", desc=True)
            .execute()
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(503, f"Could not load operational timetable or reports: {exc}")

    if not report_result.data:
        raise HTTPException(409, "No station arrival has been reported for this train and date yet.")

    # Keep only the newest report for each station/sequence; older reports remain in the audit table.
    latest = []
    seen = set()
    for item in report_result.data:
        key = str(item.get("station_code", "")).upper()
        if key not in seen:
            seen.add(key)
            latest.append(item)

    d = data()
    operational_stops = _build_operational_stops(
        timetable_frame, latest, train_number, journey_date, d["stops"]
    )

    # Model pair positions are based on zero-based route_pos, not the timetable's seq.
    try:
        pairs = build_pair_frame(operational_stops)
    except Exception as exc:
        raise HTTPException(422, f"Could not prepare operational model features: {exc}")

    observed = pairs[pairs["current_delay_observed"]]
    if observed.empty:
        raise HTTPException(409, "No usable station arrival report was found.")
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
            "latest_reported_station": str(observed.iloc[-1].get("station_code")),
        }

    cols = ["station_name", "station_code", "scheduled_arrival", "predicted_arrival", "predicted_delay_min", "has_alert", "alerts"]
    return {
        "status": "ok",
        "mode": "operational_demonstration",
        "train_number": normalize_train_number(train_number),
        "journey_date": journey_date.isoformat(),
        "as_of": result.as_of,
        "latest_reported_station": str(observed.iloc[-1].get("station_code")),
        "latest_reported_delay_min": float(observed.iloc[-1]["current_station_delay"]),
        "weather_note": "Live weather forecast is not connected; weather inputs are missing and model sentinel values are used.",
        "notes": result.notes,
        "upcoming": records(result.upcoming[[c for c in cols if c in result.upcoming.columns]]),
    }


@app.get("/api/reports")
def reports():
    stops = data()["stops"]
    valid = stops[stops.route_pos.notna() & ~stops.is_origin.astype(bool) & stops.arrival_delay_min.notna()].copy()
    cats = valid.groupby("category", dropna=False).arrival_delay_min.mean().sort_values(ascending=False).reset_index()
    stations = valid.groupby(["station_code", "station_name"], dropna=False).arrival_delay_min.agg(["mean", "count"]).reset_index()
    stations = stations[stations["count"] >= 5].sort_values("mean", ascending=False).head(12)
    return {
        "category": records(cats.rename(columns={"arrival_delay_min": "average_delay_min"})),
        "stations": records(stations.rename(columns={"mean": "average_delay_min", "count": "recorded_arrivals"})),
        "sample_size": len(valid),
    }


@app.get("/api/model-info")
def model_info():
    metadata_path = ROOT / "models" / "railpulse_simulated_metadata.json"
    if not metadata_path.exists():
        raise HTTPException(404, detail="Simulated model metadata not found")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    return {
        "model_version": metadata["model_version"],
        "dataset_type": metadata["dataset_type"],
        "trained_at": metadata["trained_at"],
        "algorithm": metadata["algorithm"],
        "training": metadata["training"],
        "testing": metadata["testing"],
        "limitations": metadata["limitations"],
    }
