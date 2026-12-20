from __future__ import annotations

import json
import joblib
import pandas as pd
import numpy as np
from datetime import datetime

from src import feature_engineering as fe
from src.model_training import fit_model, regression_metrics
from src.utils import config
from src.utils.features import build_pair_frame, get_feature_lists, make_model_matrix
from src.utils.helpers import ensure_dir, to_jsonable

BASE = config.BASE_DIR
DATA = BASE / "data" / "simulated" / "processed"
TRAIN_FILE = DATA / "simulated_train_stops.parquet"
TEST_FILE = DATA / "simulated_test_stops.parquet"
WEATHER_FILE = DATA / "simulated_weather_hourly.parquet"

MODEL_FILE = config.MODELS_DIR / "railpulse_simulated_model.pkl"
META_FILE = config.MODELS_DIR / "railpulse_simulated_metadata.json"

SAMPLE_PER_DAY = 1000
RNG = 42


def main():
    for path in (TRAIN_FILE, TEST_FILE, WEATHER_FILE, config.STATION_STATE_FILE):
        if not path.exists():
            raise FileNotFoundError(f"Required file missing: {path}")

    print("Loading simulated weather and station mapping...")
    weather = pd.read_parquet(WEATHER_FILE)
    mapping = pd.read_csv(config.STATION_STATE_FILE)

    holiday = None
    if config.HOLIDAY_CALENDAR_FILE.exists():
        holiday = pd.read_csv(config.HOLIDAY_CALENDAR_FILE)

    feature_lists = get_feature_lists(use_weather=True)
    train_samples = []

    print("Building training features day by day...")
    for day in pd.date_range("2025-01-01", "2025-12-31"):
        raw = pd.read_parquet(
            TRAIN_FILE,
            filters=[("start_date", "==", day.strftime("%Y-%m-%d"))]
        )
        if raw.empty:
            continue

        stops, _ = fe.build_stop_features(raw, weather, mapping, holiday)
        pairs = build_pair_frame(stops)
        valid = pairs[pairs["valid_for_training"]]

        if not valid.empty:
            sample = valid.sample(
                n=min(SAMPLE_PER_DAY, len(valid)),
                random_state=RNG
            )
            train_samples.append(sample)

        print(f"  {day.date()} processed", end="\r")

    if not train_samples:
        raise RuntimeError("No valid training pairs were created.")

    train_pairs = pd.concat(train_samples, ignore_index=True)
    print(f"\nTraining pairs sampled: {len(train_pairs):,}")

    print("Building the untouched 7-day test set...")
    test_parts = []
    for day in pd.date_range("2026-01-01", "2026-01-07"):
        raw = pd.read_parquet(
            TEST_FILE,
            filters=[("start_date", "==", day.strftime("%Y-%m-%d"))]
        )
        if raw.empty:
            continue

        stops, _ = fe.build_stop_features(raw, weather, mapping, holiday)
        pairs = build_pair_frame(stops)
        test_parts.append(pairs[pairs["valid_for_training"]])

    if not test_parts:
        raise RuntimeError("No valid test pairs were created.")

    test_pairs = pd.concat(test_parts, ignore_index=True)
    print(f"Valid test pairs: {len(test_pairs):,}")

    print("Training existing RailPulse Random Forest architecture...")
    model = fit_model(train_pairs, feature_lists, "delta")

    print("Evaluating on the untouched test data...")
    X_test = make_model_matrix(test_pairs, feature_lists, strict=True)
    predicted_delta = model.predict(X_test)
    predicted_delay = test_pairs["current_station_delay"].to_numpy() + predicted_delta
    actual_delay = test_pairs["target_delay"].to_numpy()

    metrics = regression_metrics(actual_delay, predicted_delay)

    ensure_dir(config.MODELS_DIR)
    joblib.dump(model, MODEL_FILE)

    metadata = {
        "model_version": "simulated-v1",
        "dataset_type": "SIMULATED",
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "algorithm": "Existing RailPulse RandomForestRegressor",
        "target_mode": "delta",
        "features": {
            "categorical": feature_lists[0],
            "numeric": feature_lists[1]
        },
        "training": {
            "source": "365 simulated days",
            "period": "2025-01-01 to 2025-12-31",
            "sampling": f"Up to {SAMPLE_PER_DAY} valid pairs per day",
            "pairs_used": int(len(train_pairs))
        },
        "testing": {
            "source": "7 untouched simulated days",
            "period": "2026-01-01 to 2026-01-07",
            "pairs_tested": int(len(test_pairs)),
            "metrics": metrics
        },
        "limitations": [
            "Training and testing data are synthetic, not independently observed railway operations.",
            "Routes and source templates are reused from the original dataset.",
            "Evaluation measures performance on simulated patterns only; it does not establish real-world accuracy."
        ]
    }

    META_FILE.write_text(
        json.dumps(to_jsonable(metadata), indent=2),
        encoding="utf-8"
    )

    print("\nSIMULATED MODEL TRAINING COMPLETE")
    print("MAE:", round(metrics["mae"], 3))
    print("RMSE:", round(metrics["rmse"], 3))
    print("R2:", round(metrics["r2"], 3))
    print("Model:", MODEL_FILE)
    print("Metadata:", META_FILE)


if __name__ == "__main__":
    main()

