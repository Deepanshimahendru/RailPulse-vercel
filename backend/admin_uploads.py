
import os
import re
import uuid
import secrets
from io import BytesIO
from datetime import datetime, timezone, date, timedelta
from zoneinfo import ZoneInfo
from pydantic import BaseModel
from pathlib import Path

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from supabase import create_client
import base64
import hashlib
import hmac
from dotenv import load_dotenv

load_dotenv()

router = APIRouter(prefix="/api/admin", tags=["Admin"])
security = HTTPBasic()

MAX_FILE_SIZE = 50 * 1024 * 1024
MAX_ROWS = 500_000

REQUIRED_COLUMNS = {
    "train_number", "train_name", "category", "start_date",
    "status", "seq", "station_code", "scheduled_arrival",
    "scheduled_departure", "actual_arrival", "actual_departure",
    "arrival_reported", "departure_reported", "arrival_delay_min",
    "departure_delay_min", "run_quality", "rollover_corrected",
    "is_unscheduled_stop", "route_pos", "is_origin",
    "is_destination", "station_visit_no",
    "station_repeated_in_journey", "arrival_observed",
    "departure_observed"
}


def get_supabase():
    url = os.getenv("SUPABASE_URL")
    key = os.getenv("SUPABASE_SERVICE_ROLE_KEY")

    if not url or not key:
        raise HTTPException(503, "Storage configuration is missing.")

    return create_client(url, key)


def verify_admin(credentials: HTTPBasicCredentials = Depends(security)):
    username = os.getenv("RAILPULSE_ADMIN_USER", "")
    stored_hash = os.getenv("RAILPULSE_ADMIN_PASSWORD_HASH", "")

    valid_user = bool(username) and secrets.compare_digest(
        credentials.username.encode("utf-8"),
        username.encode("utf-8")
    )

    valid_password = False

    try:
        scheme, iterations, salt_b64, digest_b64 = stored_hash.split("$")

        if scheme == "pbkdf2_sha256":
            salt = base64.b64decode(salt_b64)
            expected = base64.b64decode(digest_b64)

            actual = hashlib.pbkdf2_hmac(
                "sha256",
                credentials.password.encode("utf-8"),
                salt,
                int(iterations)
            )

            valid_password = hmac.compare_digest(actual, expected)

    except (ValueError, TypeError):
        valid_password = False

    if not username or not stored_hash or not (valid_user and valid_password):
        raise HTTPException(
            status_code=401,
            detail="Invalid admin credentials",
            headers={"WWW-Authenticate": "Basic"},
        )

    return credentials.username


def validate_dataset(content: bytes, filename: str):
    suffix = Path(filename).suffix.lower()

    if suffix not in {".csv", ".parquet"}:
        raise HTTPException(400, "Only CSV and Parquet files are allowed.")

    try:
        if suffix == ".csv":
            frame = pd.read_csv(BytesIO(content))
        else:
            frame = pd.read_parquet(BytesIO(content), engine="pyarrow")
    except Exception:
        raise HTTPException(400, "File could not be read. Check its format.")

    missing = REQUIRED_COLUMNS - set(frame.columns)

    if missing:
        raise HTTPException(
            400,
            f"Dataset is missing required columns: {sorted(missing)}"
        )

    if frame.empty:
        raise HTTPException(400, "Dataset is empty.")

    if len(frame) > MAX_ROWS:
        raise HTTPException(400, f"Maximum allowed rows: {MAX_ROWS}.")

    if frame["start_date"].isna().any():
        raise HTTPException(400, "Some start_date values are missing.")

    try:
        dates = pd.to_datetime(frame["start_date"], errors="raise")
    except Exception:
        raise HTTPException(400, "Invalid start_date values.")

    if frame["train_number"].isna().any() or frame["station_code"].isna().any():
        raise HTTPException(400, "Train number or station code is missing.")

    return frame, dates


@router.post("/datasets/upload")
async def upload_dataset(
    file: UploadFile = File(...),
    admin: str = Depends(verify_admin),
):
    original_name = Path(file.filename or "").name
    suffix = Path(original_name).suffix.lower()

    if suffix not in {".csv", ".parquet"}:
        raise HTTPException(400, "Only CSV and Parquet files are allowed.")

    content = await file.read(MAX_FILE_SIZE + 1)
    await file.close()

    if not content:
        raise HTTPException(400, "Uploaded file is empty.")

    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(413, "Maximum upload size is 50 MB.")

    frame, dates = validate_dataset(content, original_name)

    dataset_id = str(uuid.uuid4())
    safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", original_name)
    storage_path = f"pending/{dataset_id}/{safe_name}"

    client = get_supabase()
    bucket = os.getenv("SUPABASE_BUCKET", "railpulse-datasets")

    try:
        client.storage.from_(bucket).upload(
            storage_path,
            content,
            file_options={
                "content-type": "application/octet-stream",
                "upsert": "false",
            },
        )

        client.table("railpulse_datasets").insert({
            "id": dataset_id,
            "filename": safe_name,
            "storage_path": storage_path,
            "status": "pending",
            "row_count": int(len(frame)),
            "date_from": dates.min().date().isoformat(),
            "date_to": dates.max().date().isoformat(),
            "schema_columns": list(frame.columns),
            "uploaded_by": admin,
        }).execute()

    except Exception:
        raise HTTPException(
            500,
            "Upload could not be saved. Please check storage configuration."
        )

    return {
        "message": "Dataset uploaded and waiting for approval.",
        "dataset_id": dataset_id,
        "status": "pending",
        "rows": int(len(frame)),
    }


@router.get("/datasets/pending")
def pending_datasets(admin: str = Depends(verify_admin)):
    client = get_supabase()

    result = (
        client.table("railpulse_datasets")
        .select("*")
        .eq("status", "pending")
        .order("created_at", desc=True)
        .execute()
    )

    return result.data


@router.post("/datasets/{dataset_id}/approve")
def approve_dataset(
    dataset_id: str,
    admin: str = Depends(verify_admin),
):
    client = get_supabase()

    result = (
        client.table("railpulse_datasets")
        .update({
            "status": "approved",
            "reviewed_at": datetime.now(timezone.utc).isoformat(),
            "review_note": "Approved by admin",
        })
        .eq("id", dataset_id)
        .eq("status", "pending")
        .execute()
    )

    if not result.data:
        raise HTTPException(404, "Pending dataset not found.")

    refresh_historical_cache()

    return {
        "message": "Dataset approved.",
        "dataset_id": dataset_id
    }


@router.post("/datasets/{dataset_id}/reject")
def reject_dataset(
    dataset_id: str,
    admin: str = Depends(verify_admin),
):
    client = get_supabase()

    result = (
        client.table("railpulse_datasets")
        .update({
            "status": "rejected",
            "reviewed_at": datetime.now(timezone.utc).isoformat(),
            "review_note": "Rejected by admin",
        })
        .eq("id", dataset_id)
        .eq("status", "pending")
        .execute()
    )

    if not result.data:
        raise HTTPException(404, "Pending dataset not found.")

    return {
        "message": "Dataset rejected.",
        "dataset_id": dataset_id
    }


# Load only admin-approved datasets into historical analytics.

def load_approved_frames():
    if not os.getenv("SUPABASE_URL") or not os.getenv("SUPABASE_SERVICE_ROLE_KEY"):
        return []

    client = get_supabase()
    bucket = os.getenv("SUPABASE_BUCKET", "railpulse-datasets")

    result = (
        client.table("railpulse_datasets")
        .select("filename, storage_path")
        .eq("status", "approved")
        .execute()
    )

    frames = []

    for item in result.data or []:
        try:
            content = client.storage.from_(bucket).download(
                item["storage_path"]
            )

            frame, _ = validate_dataset(content, item["filename"])
            frames.append(frame)

        except Exception as exc:
            raise RuntimeError(
                f"Could not load approved dataset "
                f"{item.get('filename')}: {exc}"
            )

    return frames


# Callback used by main.py to clear its cached historical data.

_data_refresh_callback = None


def register_data_refresh_callback(callback):
    global _data_refresh_callback
    _data_refresh_callback = callback


def refresh_historical_cache():
    if _data_refresh_callback:
        _data_refresh_callback()

# Separate timetable upload workflow.
# Timetables are stored independently from historical training datasets.

TIMETABLE_COLUMNS = {
    "train_number",
    "train_name",
    "seq",
    "station_code",
    "station_name",
    "scheduled_arrival",
    "scheduled_departure",
    "day_offset",
}


def validate_timetable(content: bytes):
    try:
        frame = pd.read_csv(BytesIO(content))
    except Exception:
        raise HTTPException(400, "Could not read timetable CSV.")

    missing = TIMETABLE_COLUMNS - set(frame.columns)

    if missing:
        raise HTTPException(
            400,
            f"Timetable is missing columns: {sorted(missing)}"
        )

    if frame.empty:
        raise HTTPException(400, "Timetable is empty.")

    if len(frame) > MAX_ROWS:
        raise HTTPException(400, f"Maximum allowed rows: {MAX_ROWS}.")

    required_values = [
        "train_number", "train_name", "seq",
        "station_code", "station_name", "day_offset"
    ]

    if frame[required_values].isna().any().any():
        raise HTTPException(400, "Some required timetable values are missing.")

    try:
        frame["seq"] = pd.to_numeric(frame["seq"], errors="raise")
        frame["day_offset"] = pd.to_numeric(
            frame["day_offset"], errors="raise"
        )
    except Exception:
        raise HTTPException(400, "seq and day_offset must be numeric.")

    if (frame["seq"] < 1).any() or (frame["day_offset"] < 0).any():
        raise HTTPException(400, "Invalid sequence or day offset.")

    for column in ["scheduled_arrival", "scheduled_departure"]:
        values = frame[column].dropna().astype(str)
        valid = values.str.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d")
        if not valid.all():
            raise HTTPException(
                400,
                f"{column} must use HH:MM format (or be blank)."
            )

    frame["station_code"] = frame["station_code"].astype(str).str.strip().str.upper()

    if frame["station_code"].eq("").any():
        raise HTTPException(400, "Station codes cannot be blank.")

    if frame.duplicated(["train_number", "seq"]).any():
        raise HTTPException(
            400,
            "Duplicate stop sequence found for a train."
        )

    return frame


@router.post("/timetables/upload")
async def upload_timetable(
    file: UploadFile = File(...),
    admin: str = Depends(verify_admin),
):
    original_name = Path(file.filename or "").name

    if Path(original_name).suffix.lower() != ".csv":
        raise HTTPException(400, "Timetable must be a CSV file.")

    content = await file.read(MAX_FILE_SIZE + 1)
    await file.close()

    if not content:
        raise HTTPException(400, "Uploaded timetable is empty.")

    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(413, "Maximum upload size is 50 MB.")

    frame = validate_timetable(content)

    timetable_id = str(uuid.uuid4())
    safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", original_name)
    storage_path = f"timetables/{timetable_id}/{safe_name}"

    client = get_supabase()
    bucket = os.getenv("SUPABASE_BUCKET", "railpulse-datasets")

    try:
        client.storage.from_(bucket).upload(
            storage_path,
            content,
            file_options={
                "content-type": "text/csv",
                "upsert": "false",
            },
        )

        client.table("railpulse_timetables").insert({
            "id": timetable_id,
            "filename": safe_name,
            "storage_path": storage_path,
            "status": "approved",
            "row_count": int(len(frame)),
            "train_count": int(frame["train_number"].nunique()),
            "uploaded_by": admin,
        }).execute()

    except Exception:
        import logging
        logging.exception("Timetable upload failed")
        raise HTTPException(
            500,
            "Timetable could not be saved. Check the timetable table and storage."
        )
    return {
        "message": "Timetable uploaded successfully.",
        "timetable_id": timetable_id,
        "rows": int(len(frame)),
        "trains": int(frame["train_number"].nunique()),
        "status": "approved",
    }

# ---------------------------------------------------------
# Station admin arrival reporting
# ---------------------------------------------------------

INDIA_TZ = ZoneInfo("Asia/Kolkata")


class ArrivalReport(BaseModel):
    train_number: str
    journey_date: date
    station_code: str
    seq: int
    actual_arrival: datetime


def normalize_train_number(value):
    value = str(value).strip()

    if value.endswith(".0") and value[:-2].isdigit():
        value = value[:-2]

    return value


@router.post("/timetables/{timetable_id}/arrivals")
def report_station_arrival(
    timetable_id: str,
    report: ArrivalReport,
    admin: str = Depends(verify_admin),
):
    client = get_supabase()
    bucket = os.getenv("SUPABASE_BUCKET", "railpulse-datasets")

    # 1. Find the approved timetable.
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

    if timetable["status"] != "approved":
        raise HTTPException(403, "This timetable is not approved.")

    # 2. Download the timetable CSV.
    try:
        content = client.storage.from_(bucket).download(
            timetable["storage_path"]
        )
        frame = validate_timetable(content)
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(500, "Could not read the uploaded timetable.")

    # 3. Find the exact train and station sequence.
    train_number = normalize_train_number(report.train_number)
    station_code = report.station_code.strip().upper()

    matches = frame[
        (frame["train_number"].apply(normalize_train_number) == train_number)
        & (frame["station_code"].astype(str).str.strip().str.upper() == station_code)
        & (frame["seq"] == report.seq)
    ]

    if len(matches) == 0:
        raise HTTPException(
            404,
            "Train, station and sequence were not found in this timetable."
        )

    if len(matches) > 1:
        raise HTTPException(
            400,
            "Multiple matching timetable stops found."
        )

    stop = matches.iloc[0]

    # 4. Check scheduled arrival.
    if pd.isna(stop["scheduled_arrival"]):
        raise HTTPException(
            400,
            "This station has no scheduled arrival time."
        )

    try:
        scheduled_clock = datetime.strptime(
            str(stop["scheduled_arrival"]),
            "%H:%M"
        ).time()

        scheduled_date = (
            report.journey_date
            + timedelta(days=int(stop["day_offset"]))
        )

        scheduled_dt = datetime.combine(
            scheduled_date,
            scheduled_clock,
            tzinfo=INDIA_TZ
        )

    except Exception:
        raise HTTPException(
            400,
            "Could not calculate the scheduled arrival time."
        )

    # 5. Interpret actual arrival in Indian time.
    actual_dt = report.actual_arrival

    if actual_dt.tzinfo is None:
        actual_dt = actual_dt.replace(tzinfo=INDIA_TZ)
    else:
        actual_dt = actual_dt.astimezone(INDIA_TZ)

    # 6. Calculate delay in minutes.
    delay_minutes = int(round(
        (actual_dt - scheduled_dt).total_seconds() / 60
    ))

    # 7. Save the report. Never overwrite previous reports.
    try:
        result = client.table("railpulse_station_arrivals").insert({
            "timetable_id": timetable_id,
            "train_number": train_number,
            "journey_date": report.journey_date.isoformat(),
            "station_code": station_code,
            "actual_arrival": actual_dt.isoformat(),
            "scheduled_arrival": scheduled_dt.isoformat(),
            "delay_minutes": delay_minutes,
            "reported_by": admin,
        }).execute()

    except Exception:
        import logging
        logging.exception("Station arrival report failed")
        raise HTTPException(
            500,
            "Arrival report could not be saved."
        )

    return {
        "message": "Station arrival reported successfully.",
        "train_number": train_number,
        "station_code": station_code,
        "sequence": report.seq,
        "scheduled_arrival": scheduled_dt.isoformat(),
        "actual_arrival": actual_dt.isoformat(),
        "delay_minutes": delay_minutes,
        "reported_by": admin,
    }

class BulkArrivalUpload(BaseModel):
    timetable_id: str


@router.post("/timetables/{timetable_id}/arrivals/upload")
async def upload_arrivals_csv(
    timetable_id: str,
    file: UploadFile = File(...),
    admin: str = Depends(verify_admin),
):
    filename = Path(file.filename or "").name

    if Path(filename).suffix.lower() != ".csv":
        raise HTTPException(400, "Operational data must be a CSV file.")

    content = await file.read(MAX_FILE_SIZE + 1)
    await file.close()

    if not content:
        raise HTTPException(400, "Uploaded CSV is empty.")

    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(413, "Maximum upload size is 50 MB.")

    try:
        frame = pd.read_csv(BytesIO(content))
    except Exception:
        raise HTTPException(400, "Could not read operational CSV.")

    required = {
        "train_number",
        "journey_date",
        "station_code",
        "seq",
        "actual_arrival",
    }

    missing = required - set(frame.columns)

    if missing:
        raise HTTPException(
            400,
            f"Operational CSV is missing columns: {sorted(missing)}"
        )

    if frame.empty or len(frame) > MAX_ROWS:
        raise HTTPException(400, "CSV is empty or exceeds the row limit.")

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

    if timetable["status"] != "approved":
        raise HTTPException(403, "Timetable is not approved.")

    try:
        timetable_content = client.storage.from_(bucket).download(
            timetable["storage_path"]
        )
        timetable_frame = validate_timetable(timetable_content)
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(500, "Could not read approved timetable.")

    saved = 0
    errors = []

    for index, row in frame.iterrows():
        try:
            report = ArrivalReport(
                train_number=str(row["train_number"]),
                journey_date=pd.to_datetime(
                    row["journey_date"], errors="raise"
                ).date(),
                station_code=str(row["station_code"]).strip().upper(),
                seq=int(row["seq"]),
                actual_arrival=pd.to_datetime(
                    row["actual_arrival"], errors="raise"
                ).to_pydatetime(),
            )

            train_number = normalize_train_number(report.train_number)
            station_code = report.station_code

            matches = timetable_frame[
                (
                    timetable_frame["train_number"].apply(
                        normalize_train_number
                    ) == train_number
                )
                & (
                    timetable_frame["station_code"].astype(str).str.strip().str.upper()
                    == station_code
                )
                & (
                    pd.to_numeric(timetable_frame["seq"], errors="coerce")
                    == report.seq
                )
            ]

            if len(matches) != 1:
                raise ValueError("Train, station and sequence do not match timetable.")

            stop = matches.iloc[0]

            if pd.isna(stop["scheduled_arrival"]):
                raise ValueError("Station has no scheduled arrival.")

            scheduled_clock = datetime.strptime(
                str(stop["scheduled_arrival"]), "%H:%M"
            ).time()

            scheduled_date = report.journey_date + timedelta(
                days=int(stop["day_offset"])
            )

            scheduled_dt = datetime.combine(
                scheduled_date, scheduled_clock, tzinfo=INDIA_TZ
            )

            actual_dt = report.actual_arrival

            if actual_dt.tzinfo is None:
                actual_dt = actual_dt.replace(tzinfo=INDIA_TZ)
            else:
                actual_dt = actual_dt.astimezone(INDIA_TZ)

            delay_minutes = int(round(
                (actual_dt - scheduled_dt).total_seconds() / 60
            ))

            client.table("railpulse_station_arrivals").insert({
                "timetable_id": timetable_id,
                "train_number": train_number,
                "journey_date": report.journey_date.isoformat(),
                "station_code": station_code,
                "actual_arrival": actual_dt.isoformat(),
                "scheduled_arrival": scheduled_dt.isoformat(),
                "delay_minutes": delay_minutes,
                "reported_by": admin,
            }).execute()

            saved += 1

        except Exception as exc:
            errors.append({
                "row": int(index) + 2,
                "error": str(exc),
            })

    return {
        "message": "Operational CSV processed.",
        "saved": saved,
        "failed": len(errors),
        "errors": errors[:20],
    }

@router.get("/arrivals")
def list_arrival_reports(admin: str = Depends(verify_admin)):
    try:
        client = get_supabase()

        result = (
            client.table("railpulse_station_arrivals")
            .select(
                "timetable_id, train_number, journey_date, "
                "station_code, scheduled_arrival, actual_arrival, "
                "delay_minutes, reported_by, created_at"
            )
            .order("created_at", desc=True)
            .limit(500)
            .execute()
        )

        return {
            "status": "ok",
            "count": len(result.data or []),
            "reports": result.data or [],
        }

    except Exception as exc:
        raise HTTPException(
            503,
            f"Could not load station arrival reports: {exc}",
        )
