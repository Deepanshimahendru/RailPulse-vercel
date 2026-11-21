"""Operational (current running) data: CSV validation, storage and admin authentication.

Operational records are kept in ``data/uploads/operational_data`` - completely separate from
the historical training data. Nothing here is ever fabricated: only rows an admin uploads.
"""
from __future__ import annotations

import argparse
import base64
import getpass
import hashlib
import hmac
import io
import json
import os
import secrets
import time
from datetime import datetime

import numpy as np
import pandas as pd

from src import feature_engineering as fe
from src.utils import config
from src.utils.helpers import backup_file, ensure_dir, to_jsonable

REQUIRED_COLUMNS = [
    "train_number", "train_name", "start_date", "station_code", "station_name", "seq",
    "scheduled_arrival", "actual_arrival", "scheduled_departure", "actual_departure",
    "status", "data_updated_at",
]
OPTIONAL_COLUMNS = ["category", "remarks"]
KEY = ["train_number", "start_date", "seq"]
TIME_COLUMNS = ["scheduled_arrival", "actual_arrival", "scheduled_departure", "actual_departure"]
VALID_STATUS = {"running", "completed", "diverted", "partially_cancelled", "cancelled", "incomplete", "not_started"}


# --------------------------------------------------------------------------
# Template
# --------------------------------------------------------------------------
def template_csv() -> str:
    """Example CSV (clearly marked sample rows) for download."""
    rows = [
        ["12345", "SAMPLE EXPRESS", "2026-11-15", "AAA", "Sample Station A", 1, "", "", "2026-11-15 08:00", "2026-11-15 08:05", "running", "2026-11-15 08:10"],
        ["12345", "SAMPLE EXPRESS", "2026-11-15", "BBB", "Sample Station B", 2, "2026-11-15 09:30", "2026-11-15 09:42", "2026-11-15 09:32", "", "running", "2026-11-15 09:45"],
        ["12345", "SAMPLE EXPRESS", "2026-11-15", "CCC", "Sample Station C", 3, "2026-11-15 11:00", "", "", "", "running", "2026-11-15 09:45"],
    ]
    buffer = io.StringIO()
    pd.DataFrame(rows, columns=REQUIRED_COLUMNS).to_csv(buffer, index=False)
    return buffer.getvalue()


def write_template():
    ensure_dir(config.TEMPLATE_DIR)
    config.OPERATIONAL_TEMPLATE_FILE.write_text(template_csv(), encoding="utf-8")


# --------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------
def _parse_time(series: pd.Series) -> pd.Series:
    parsed = pd.to_datetime(series.replace("", np.nan), errors="coerce", utc=False)
    if getattr(parsed.dt, "tz", None) is None:
        return parsed.dt.tz_localize(config.TIMEZONE, ambiguous="NaT", nonexistent="NaT")
    return parsed.dt.tz_convert(config.TIMEZONE)


def validate_operational_csv(raw: pd.DataFrame):
    """Validate an uploaded frame. Returns ``(clean_frame_or_None, report)``.

    ``report`` = {"ok", "errors", "warnings", "rows_in", "rows_valid", "rows_dropped"}.
    Naive timestamps are read as IST. Rows with an unusable key are dropped and counted.
    """
    errors: list[str] = []
    warnings: list[str] = []
    report = {"ok": False, "errors": errors, "warnings": warnings, "rows_in": int(len(raw)), "rows_valid": 0, "rows_dropped": 0}

    frame = raw.copy()
    frame.columns = [str(c).strip().lower() for c in frame.columns]
    missing = [c for c in REQUIRED_COLUMNS if c not in frame.columns]
    if missing:
        errors.append("Missing required column(s): " + ", ".join(missing))
        return None, report
    if frame.empty:
        errors.append("The file has no data rows.")
        return None, report

    frame = frame.astype(object).where(frame.notna(), None)
    for col in frame.columns:
        frame[col] = frame[col].map(lambda v: v.strip() if isinstance(v, str) else v)

    frame["train_number"] = frame["train_number"].map(lambda v: None if v in (None, "") else str(v).strip())
    frame["train_number"] = frame["train_number"].map(
        lambda v: v[:-2] if isinstance(v, str) and v.endswith(".0") and v[:-2].isdigit() else v
    )
    frame["station_code"] = frame["station_code"].map(lambda v: None if v in (None, "") else str(v).strip().upper())
    frame["start_date"] = pd.to_datetime(frame["start_date"], errors="coerce").dt.date
    frame["seq"] = pd.to_numeric(frame["seq"], errors="coerce")
    for col in TIME_COLUMNS + ["data_updated_at"]:
        original = frame[col].copy()
        parsed = _parse_time(original)
        # Do not silently turn a supplied but unparseable timestamp into a missing
        # value. In particular, out-of-range dates (for example year 2999) can
        # otherwise become NaT and bypass the future-actual-time safety check.
        supplied = original.map(lambda v: v is not None and str(v).strip() != "")
        invalid = supplied & parsed.isna()
        if invalid.any():
            errors.append(
                f"{int(invalid.sum())} row(s) have invalid {col} timestamp(s); "
                "use a valid date/time or leave the field blank."
            )
        frame[col] = parsed
    if errors:
        return None, report

    frame["status"] = frame["status"].map(lambda v: "running" if v in (None, "") else str(v).strip().lower())

    bad_key = (
        frame["train_number"].isna() | frame["station_code"].isna() | frame["start_date"].isna()
        | frame["seq"].isna() | (frame["seq"] % 1 != 0) | (frame["seq"] < 1)
    )
    if bad_key.any():
        warnings.append(f"{int(bad_key.sum())} row(s) dropped: missing/invalid train_number, station_code, start_date or seq.")
    frame = frame[~bad_key].copy()
    frame["seq"] = frame["seq"].astype(int)

    unknown_status = ~frame["status"].isin(VALID_STATUS)
    if unknown_status.any():
        warnings.append(f"{int(unknown_status.sum())} row(s) have an unrecognised status; kept as 'incomplete'.")
        frame.loc[unknown_status, "status"] = "incomplete"

    no_update = frame["data_updated_at"].isna()
    if no_update.any():
        warnings.append(f"{int(no_update.sum())} row(s) have no valid data_updated_at; the upload time is used for them.")
        frame.loc[no_update, "data_updated_at"] = pd.Timestamp.now(tz=config.TIMEZONE)

    now = pd.Timestamp.now(tz=config.TIMEZONE)
    future = frame["data_updated_at"] > now + pd.Timedelta(minutes=10)
    if future.any():
        warnings.append(f"{int(future.sum())} row(s) have data_updated_at in the future.")
    for col in ("actual_arrival", "actual_departure"):
        after = frame[col] > now + pd.Timedelta(minutes=10)
        if after.any():
            errors.append(f"{int(after.sum())} row(s) have {col} in the future - actual times cannot be in the future.")
    if errors:
        return None, report

    dup = frame.duplicated(KEY, keep=False)
    if dup.any():
        warnings.append(
            f"{int(dup.sum())} row(s) share the same (train_number, start_date, seq); "
            "the row with the latest data_updated_at is kept."
        )
        frame = frame.sort_values("data_updated_at", kind="mergesort").drop_duplicates(KEY, keep="last")

    unscheduled = frame["scheduled_arrival"].isna() & frame["scheduled_departure"].isna()
    if unscheduled.any():
        warnings.append(f"{int(unscheduled.sum())} row(s) have no scheduled time; treated as unscheduled stops.")
    order = frame.sort_values(KEY[:2] + ["seq"])
    for col in ("scheduled_arrival", "scheduled_departure"):
        back = (
            order.dropna(subset=[col]).groupby(["train_number", "start_date"])[col].diff() < pd.Timedelta(0)
        ).sum()
        if back:
            warnings.append(f"{int(back)} scheduled time(s) in {col} go backwards along the route - please check the file.")

    for col in OPTIONAL_COLUMNS:
        if col not in frame.columns:
            frame[col] = None
    frame = frame[REQUIRED_COLUMNS + OPTIONAL_COLUMNS].sort_values(KEY).reset_index(drop=True)
    report.update(ok=True, rows_valid=int(len(frame)), rows_dropped=int(report["rows_in"] - len(frame)))
    return frame, report


# --------------------------------------------------------------------------
# Storage
# --------------------------------------------------------------------------
def _read_store() -> pd.DataFrame:
    if not config.OPERATIONAL_STORE_FILE.exists():
        return pd.DataFrame(columns=REQUIRED_COLUMNS + OPTIONAL_COLUMNS)
    frame = pd.read_csv(config.OPERATIONAL_STORE_FILE, dtype=str, keep_default_na=False)
    cleaned, report = validate_operational_csv(frame)
    return cleaned if cleaned is not None else pd.DataFrame(columns=REQUIRED_COLUMNS + OPTIONAL_COLUMNS)


def read_meta() -> dict:
    if config.OPERATIONAL_META_FILE.exists():
        try:
            return json.loads(config.OPERATIONAL_META_FILE.read_text(encoding="utf-8"))
        except ValueError:
            return {}
    return {}


def apply_upload(clean: pd.DataFrame, filename: str = "upload.csv", mode: str = "merge") -> dict:
    """Store validated rows. ``mode``: ``merge`` (newer data_updated_at wins) or ``replace``.

    The previous store is backed up first. Returns a summary dict.
    """
    if mode not in ("merge", "replace"):
        raise ValueError("mode must be 'merge' or 'replace'")
    ensure_dir(config.OPERATIONAL_DIR)
    ensure_dir(config.OPERATIONAL_INCOMING_DIR)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe = "".join(ch for ch in os.path.basename(filename) if ch.isalnum() or ch in "._-") or "upload.csv"
    incoming = config.OPERATIONAL_INCOMING_DIR / f"{stamp}_{safe}"
    clean.to_csv(incoming, index=False)

    existing = _read_store()
    before = len(existing)
    if config.OPERATIONAL_STORE_FILE.exists():
        backup_file(config.OPERATIONAL_STORE_FILE, config.OPERATIONAL_BACKUP_DIR)
    if mode == "replace" or existing.empty:
        merged = clean.copy()
    else:
        merged = pd.concat([existing, clean], ignore_index=True)
        merged = merged.sort_values("data_updated_at", kind="mergesort").drop_duplicates(KEY, keep="last")
    merged = merged.sort_values(KEY).reset_index(drop=True)
    merged.to_csv(config.OPERATIONAL_STORE_FILE, index=False)

    meta = {
        "last_updated_at": datetime.now().isoformat(timespec="seconds"),
        "last_file": safe,
        "mode": mode,
        "rows_in_store": int(len(merged)),
        "rows_uploaded": int(len(clean)),
        "rows_before": int(before),
        "journeys_in_store": int(merged[["train_number", "start_date"]].drop_duplicates().shape[0]),
        "latest_data_updated_at": str(merged["data_updated_at"].max()),
    }
    config.OPERATIONAL_META_FILE.write_text(json.dumps(to_jsonable(meta), indent=2), encoding="utf-8")
    return meta


def clear_store() -> bool:
    """Remove the operational store (backed up first). Historical data is untouched."""
    if config.OPERATIONAL_STORE_FILE.exists():
        backup_file(config.OPERATIONAL_STORE_FILE, config.OPERATIONAL_BACKUP_DIR)
        config.OPERATIONAL_STORE_FILE.unlink()
        if config.OPERATIONAL_META_FILE.exists():
            config.OPERATIONAL_META_FILE.unlink()
        return True
    return False


def to_clean_stops(records: pd.DataFrame) -> pd.DataFrame:
    """Convert operational rows to the same stop schema the model uses (no weather attached)."""
    r = records.copy()
    r["train_name"] = r["train_name"].fillna("")
    if "category" not in r.columns:
        r["category"] = None
    for col in TIME_COLUMNS:
        r[col] = pd.to_datetime(r[col])
    r["arrival_reported"] = r["actual_arrival"].notna()
    r["departure_reported"] = r["actual_departure"].notna()
    r["arrival_delay_min"] = (r["actual_arrival"] - r["scheduled_arrival"]).dt.total_seconds() / 60.0
    r["departure_delay_min"] = (r["actual_departure"] - r["scheduled_departure"]).dt.total_seconds() / 60.0
    r["arrival_observed"] = r["arrival_delay_min"].notna()
    r["departure_observed"] = r["departure_delay_min"].notna()
    r["run_quality"] = np.float32(1.0)
    r["rollover_corrected"] = False
    r["is_unscheduled_stop"] = r["scheduled_arrival"].isna() & r["scheduled_departure"].isna()
    r = r.sort_values(KEY).reset_index(drop=True)
    jk = ["train_number", "start_date"]
    sched = ~r["is_unscheduled_stop"]
    r["route_pos"] = pd.array([pd.NA] * len(r), dtype="Int64")
    r.loc[sched, "route_pos"] = (r[sched].groupby(jk).cumcount() + 1).astype("Int64")
    last_pos = r.groupby(jk)["route_pos"].transform("max")
    r["is_origin"] = (r["route_pos"] == 1).fillna(False).astype(bool)
    r["is_destination"] = (r["route_pos"] == last_pos).fillna(False).astype(bool)
    r["station_visit_no"] = r.groupby(jk + ["station_code"]).cumcount() + 1
    r["station_repeated_in_journey"] = r.groupby(jk + ["station_code"])["seq"].transform("size") > 1
    return r


def load_operational_stops():
    """Operational stop table with the model's stop features, or ``None`` if nothing is stored."""
    store = _read_store()
    if store.empty:
        return None
    clean = to_clean_stops(store)
    mapping = fe.load_station_mapping() if config.STATION_STATE_FILE.exists() else None
    stops, _ = fe.build_stop_features(clean, weather=None, mapping=mapping, holiday=None)
    # weather stays missing: it is only attached later from a real forecast
    return stops


# --------------------------------------------------------------------------
# Admin authentication (PBKDF2-HMAC-SHA256, salted; credentials from environment only)
# --------------------------------------------------------------------------
PBKDF2_ITERATIONS = 310_000


def hash_password(password: str, salt: bytes | None = None, iterations: int = PBKDF2_ITERATIONS) -> str:
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return "pbkdf2_sha256${}${}${}".format(
        iterations, base64.b64encode(salt).decode(), base64.b64encode(digest).decode()
    )


def verify_password(password: str, stored: str) -> bool:
    try:
        scheme, iterations, salt_b64, digest_b64 = stored.split("$")
        if scheme != "pbkdf2_sha256":
            return False
        salt, expected = base64.b64decode(salt_b64), base64.b64decode(digest_b64)
        actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, int(iterations))
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(actual, expected)


def admin_configured() -> bool:
    return bool(os.environ.get(config.ADMIN_USER_ENV) and os.environ.get(config.ADMIN_PASSWORD_HASH_ENV))


class LoginThrottle:
    """Allow ``max_attempts`` failures per ``window`` seconds (kept in memory per session)."""

    def __init__(self, max_attempts: int = 5, window: float = 300.0, clock=time.time):
        self.max_attempts, self.window, self.clock = max_attempts, window, clock
        self.failures: list[float] = []

    def blocked(self) -> bool:
        now = self.clock()
        self.failures = [t for t in self.failures if now - t < self.window]
        return len(self.failures) >= self.max_attempts

    def record_failure(self):
        self.failures.append(self.clock())

    def reset(self):
        self.failures = []


def authenticate(username: str, password: str, throttle: LoginThrottle | None = None) -> tuple[bool, str]:
    """Check credentials from the environment. Returns ``(ok, message)``."""
    if not admin_configured():
        return False, (
            f"Admin login is not configured. Set {config.ADMIN_USER_ENV} and {config.ADMIN_PASSWORD_HASH_ENV} "
            "(see README)."
        )
    if throttle is not None and throttle.blocked():
        return False, "Too many failed attempts. Please wait a few minutes and try again."
    user_ok = hmac.compare_digest(username.encode(), os.environ[config.ADMIN_USER_ENV].encode())
    pass_ok = verify_password(password, os.environ[config.ADMIN_PASSWORD_HASH_ENV])
    if user_ok and pass_ok:
        if throttle is not None:
            throttle.reset()
        return True, "Signed in."
    if throttle is not None:
        throttle.record_failure()
    return False, "Invalid username or password."


def _cli():
    parser = argparse.ArgumentParser(description="Generate an admin password hash for RailPulse.")
    parser.add_argument("--hash-password", action="store_true", help="prompt for a password and print its hash")
    args = parser.parse_args()
    if args.hash_password:
        first = getpass.getpass("New admin password: ")
        if len(first) < 10:
            raise SystemExit("Use at least 10 characters.")
        if first != getpass.getpass("Repeat password: "):
            raise SystemExit("Passwords do not match.")
        print(hash_password(first))
    else:
        parser.print_help()


if __name__ == "__main__":
    _cli()
