"""Central configuration: paths, thresholds and feature switches for RailPulse.

All paths are built with pathlib so they work on Windows, macOS and Linux.
Nothing here reads or writes files.
"""
import os
from pathlib import Path

# --------------------------------------------------------------------------
# Project paths
# --------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
UPLOAD_DIR = DATA_DIR / "uploads"
TEMPLATE_DIR = DATA_DIR / "templates"
# Operational (current-running) uploads live here, separate from historical data.
OPERATIONAL_DIR = UPLOAD_DIR / "operational_data"
OPERATIONAL_INCOMING_DIR = OPERATIONAL_DIR / "incoming"
OPERATIONAL_STORE_FILE = OPERATIONAL_DIR / "operational_records.csv"
OPERATIONAL_META_FILE = OPERATIONAL_DIR / "operational_meta.json"
OPERATIONAL_TEMPLATE_FILE = TEMPLATE_DIR / "operational_template.csv"

MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
BACKUP_DIR = BASE_DIR / "backups"
OPERATIONAL_BACKUP_DIR = BACKUP_DIR / "operational"

# Historical (training) data
RAW_RAILWAY_FILE = RAW_DIR / "2026-10-10.parquet"
STATIONS_JSON = RAW_DIR / "stations.json"
CLEAN_RAILWAY_FILE = PROCESSED_DIR / "railway_clean.parquet"      # Phase 1 output
FEATURES_FILE = PROCESSED_DIR / "railway_features.parquet"
WEATHER_FILE = PROCESSED_DIR / "weather_hourly.parquet"
STATION_STATE_FILE = PROCESSED_DIR / "station_state_mapping.csv"
HOLIDAY_CALENDAR_FILE = PROCESSED_DIR / "holiday_calendar.csv"

# Model artefacts
MODEL_FILE = MODELS_DIR / "railpulse_model.pkl"
MODEL_V1_FILE = MODELS_DIR / "railpulse_model_v1.pkl"             # backup of the original model
MODEL_METADATA_FILE = MODELS_DIR / "model_metadata.json"
MODEL_VERSION = "v2"

# Reports
QUALITY_REPORT_FILE = REPORTS_DIR / "data_quality_report.json"
ROLLOVER_CORRECTIONS_FILE = REPORTS_DIR / "rollover_corrections.csv"
FEATURE_BUILD_REPORT_FILE = REPORTS_DIR / "feature_build_report.json"
EVALUATION_FILE = REPORTS_DIR / "model_evaluation.json"
EVALUATION_FOLDS_FILE = REPORTS_DIR / "model_evaluation_folds.csv"
HORIZON_EVALUATION_FILE = REPORTS_DIR / "horizon_evaluation.csv"
PREDICTIONS_FILE = REPORTS_DIR / "predictions.csv"
FEATURE_IMPORTANCE_FILE = REPORTS_DIR / "feature_importance.csv"
FEATURE_IMPORTANCE_GROUPED_FILE = REPORTS_DIR / "feature_importance_grouped.csv"

# --------------------------------------------------------------------------
# Data-cleaning thresholds
# --------------------------------------------------------------------------
TIMEZONE = "Asia/Kolkata"

# A scheduled arrival that is later than the same stop's scheduled departure by
# more than this many minutes is treated as a midnight date-rollover error
# (arrival stamped with the departure's date, i.e. one day too late).
ROLLOVER_MIN_GAP_MIN = 720

# Arrival delays below this are far outside any real early arrival and indicate a
# date error. Used only as a validation check after cleaning.
SUSPECT_NEGATIVE_DELAY_MIN = -600

# Very large positive delays are real in Indian Railways data, so they are NOT
# altered; they are only counted in the quality report for review.
HIGH_DELAY_REVIEW_MIN = 600

# --------------------------------------------------------------------------
# Feature switches
# --------------------------------------------------------------------------
# The holiday feature-engineering logic and holiday_calendar.csv are kept in the
# project, but the current calendar is empty (holiday_flag is 0 on every row), so
# the flag carries no information. It stays OFF as a model feature until a
# properly sourced national/regional calendar and enough dated data exist.
USE_HOLIDAY_FEATURE = False

# With only four calendar days (one of them a partial Saturday) a weekend effect
# cannot be learned and would be confounded with "the last day". Kept in the
# stop-level data, but OFF as a model feature until more days are available.
USE_WEEKEND_FEATURE = False

# --------------------------------------------------------------------------
# Model settings
# --------------------------------------------------------------------------
# Missing numeric inputs are replaced by this explicit sentinel (together with a
# *_missing indicator where meaningful). It is NOT a statistical imputation.
# A missing *current delay* is never filled: prediction is refused instead.
MISSING_SENTINEL = -999.0

# Same Random Forest settings as the original (v1) model.
RF_PARAMS = dict(
    n_estimators=100,
    max_depth=15,
    min_samples_split=5,
    random_state=42,
    n_jobs=-1,
)

MAX_PREDICTION_HORIZON = 60       # upcoming stations predicted in one roll-forward
EVALUATION_HORIZON = 5            # horizons scored in the date-wise evaluation
BOOTSTRAP_RESAMPLES = 1000

# Plausible physical ranges for weather values; anything outside becomes missing.
WEATHER_RANGES = {
    "temperature": (-20.0, 55.0),
    "humidity": (0.0, 100.0),
    "precipitation": (0.0, 200.0),
    "wind_speed": (0.0, 200.0),
}

# --------------------------------------------------------------------------
# Alerts / analytics
# --------------------------------------------------------------------------
MIN_OBS_STATION_PROFILE = 30       # arrivals needed before a station profile is trusted
STATION_HIGH_DELAY_QUANTILE = 0.90
RAIN_ALERT_MM = 2.0                # mm per hour
WIND_ALERT_KMH = 30.0
DELAY_GROWTH_ALERT_MIN = 10.0

# --------------------------------------------------------------------------
# Admin / weather settings (values come from the environment, never from code)
# --------------------------------------------------------------------------
ADMIN_USER_ENV = "RAILPULSE_ADMIN_USER"
ADMIN_PASSWORD_HASH_ENV = "RAILPULSE_ADMIN_PASSWORD_HASH"
LIVE_WEATHER_ENV = "RAILPULSE_LIVE_WEATHER"          # "0" disables forecast calls
FORECAST_API_URL = "https://api.open-meteo.com/v1/forecast"
WEATHER_TIMEOUT_SECONDS = 10


def live_weather_enabled() -> bool:
    return os.environ.get(LIVE_WEATHER_ENV, "1").strip() not in {"0", "false", "False", "no"}
