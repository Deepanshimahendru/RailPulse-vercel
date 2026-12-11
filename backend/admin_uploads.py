
import os
import re
import uuid
import secrets
from io import BytesIO
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from supabase import create_client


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
    username = os.getenv("ADMIN_USERNAME", "")
    password = os.getenv("ADMIN_PASSWORD", "")

    valid_user = secrets.compare_digest(
        credentials.username.encode(), username.encode()
    )
    valid_password = secrets.compare_digest(
        credentials.password.encode(), password.encode()
    )

    if not username or not password or not (valid_user and valid_password):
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
