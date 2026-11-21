"""Train and honestly evaluate the RailPulse next-station delay model.

Run from the project root:   python -m src.model_training

What this does
--------------
1. Builds consecutive-station *pair rows* from the cleaned data with the SHARED feature
   definition (src/utils/features.py) - the same code the prediction engine uses.
2. Date-wise (rolling-origin) evaluation: for each test day D, train only on pairs whose
   *target* was already recorded before D 00:00 IST, and test on pairs whose current
   observation falls on D. The model, the carry-forward baseline and every ablation are
   scored on exactly the same test rows.
3. Reports MAE, RMSE and R2, a paired bootstrap (by journey) for the MAE/RMSE difference to
   the carry-forward baseline, multi-step (chained) accuracy, and the original v1 model on
   the last test day (non-origin rows only, because v1 cannot use origin departure delays).
4. Trains the final model on all valid pairs, backs up the previous model and reports,
   and writes models/model_metadata.json (feature order, sentinel, limitations).

The target is the CHANGE in delay between the current and next station, so the model must
estimate how the delay changes rather than copying it forward.
Nothing here claims accuracy beyond the four available days.
"""
from __future__ import annotations

import json
import platform
import shutil
import warnings
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src import feature_engineering as fe
from src.services.prediction_service import rollout
from src.utils import config
from src.utils.features import (
    FORBIDDEN_FEATURES,
    JOURNEY_KEY,
    build_pair_frame,
    get_feature_lists,
    make_model_matrix,
    predict_next_delay,
)
from src.utils.helpers import backup_file, ensure_dir, to_jsonable

PRIMARY = "full_delta"
VARIANTS = {
    # name: (use_weather_features, target_mode)
    "full_delta": (True, "delta"),
    "full_direct": (True, "direct"),
    "no_weather_delta": (False, "delta"),
}


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def regression_metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_pred - y_true
    sse = float(np.sum(err ** 2))
    sst = float(np.sum((y_true - y_true.mean()) ** 2))
    return {
        "n": int(len(y_true)),
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "r2": float(1.0 - sse / sst) if sst > 0 else float("nan"),
    }


def paired_bootstrap(y_true, pred_baseline, pred_model, groups, n_boot=None, seed=42) -> dict:
    """Bootstrap by journey: improvement = baseline error - model error (positive = model better)."""
    n_boot = n_boot or config.BOOTSTRAP_RESAMPLES
    y = np.asarray(y_true, dtype=float)
    eb = np.asarray(pred_baseline, dtype=float) - y
    em = np.asarray(pred_model, dtype=float) - y
    codes, _ = pd.factorize(pd.Series(list(groups)))
    n_groups = codes.max() + 1
    count = np.bincount(codes, minlength=n_groups).astype(float)
    sums = {
        "ab": np.bincount(codes, weights=np.abs(eb), minlength=n_groups),
        "am": np.bincount(codes, weights=np.abs(em), minlength=n_groups),
        "sb": np.bincount(codes, weights=eb ** 2, minlength=n_groups),
        "sm": np.bincount(codes, weights=em ** 2, minlength=n_groups),
    }
    rng = np.random.default_rng(seed)
    mae_diff = np.empty(n_boot)
    rmse_diff = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n_groups, n_groups)
        total = count[idx].sum()
        mae_diff[i] = (sums["ab"][idx].sum() - sums["am"][idx].sum()) / total
        rmse_diff[i] = np.sqrt(sums["sb"][idx].sum() / total) - np.sqrt(sums["sm"][idx].sum() / total)

    def summary(values):
        return {
            "mean": float(values.mean()),
            "ci95_low": float(np.percentile(values, 2.5)),
            "ci95_high": float(np.percentile(values, 97.5)),
        }

    return {"resamples": int(n_boot), "mae_improvement": summary(mae_diff), "rmse_improvement": summary(rmse_diff)}


def verdict_from_bootstrap(boot: dict, n_folds: int) -> dict:
    mae = boot["mae_improvement"]
    low, high = mae["ci95_low"], mae["ci95_high"]
    if low > 0:
        status = "improvement_supported"
        text = (
            f"On {n_folds} date-wise test day(s) the model's MAE is lower than carry-forward by "
            f"{mae['mean']:.2f} min (95% bootstrap interval {low:.2f} to {high:.2f}). This covers only the "
            "available days and should not be generalised."
        )
    elif high < 0:
        status = "worse_than_carry_forward"
        text = (
            f"The model's MAE is HIGHER than carry-forward by {-mae['mean']:.2f} min "
            f"(95% interval {low:.2f} to {high:.2f})."
        )
    else:
        status = "improvement_not_supported"
        text = (
            f"The MAE difference to carry-forward ({mae['mean']:.2f} min, 95% interval {low:.2f} to {high:.2f}) "
            "includes zero, so an improvement over carry-forward is not demonstrated with this data."
        )
    return {"status": status, "text": text}


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------
def build_pipeline(feature_lists) -> Pipeline:
    categorical, numeric = feature_lists
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), list(categorical)),
            ("num", "passthrough", list(numeric)),
        ]
    )
    return Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", RandomForestRegressor(**config.RF_PARAMS)),
    ])


def fit_model(train_pairs, feature_lists, target_mode) -> Pipeline:
    X = make_model_matrix(train_pairs, feature_lists)
    y = train_pairs["delay_change"] if target_mode == "delta" else train_pairs["target_delay"]
    pipeline = build_pipeline(feature_lists)
    pipeline.fit(X, y.to_numpy(dtype=float))
    return pipeline


# --------------------------------------------------------------------------
# v1 comparison
# --------------------------------------------------------------------------
V1_FEATURES = [
    "category", "station_code", "state", "seq", "scheduled_arrival_hour", "scheduled_departure_hour",
    "previous_station_delay", "current_station_delay", "rush_hour_flag", "weekend_flag", "holiday_flag",
    "temperature", "humidity", "precipitation", "wind_speed", "weather_missing",
]


def v1_inputs(pairs: pd.DataFrame) -> pd.DataFrame:
    """Rebuild the ORIGINAL v1 inputs (arrival-based current delay, previous arrival delay)."""
    x = pd.DataFrame(index=pairs.index)
    x["category"] = pairs["category"]
    x["station_code"] = pairs["station_code"]
    x["state"] = pairs["state"].where(pairs["state"].notna(), "Unknown")
    x["seq"] = pairs["seq"]
    x["scheduled_arrival_hour"] = pairs["scheduled_arrival_hour"]
    x["scheduled_departure_hour"] = pairs["scheduled_departure_hour"]
    x["previous_station_delay"] = pairs["previous_arrival_delay_min"]
    x["current_station_delay"] = pairs["arrival_delay_min"]
    for col in ("rush_hour_flag", "weekend_flag", "holiday_flag", "temperature", "humidity",
                "precipitation", "wind_speed"):
        x[col] = pairs[col]
    x["weather_missing"] = pairs["temperature"].isna().astype(int)
    return x[V1_FEATURES]


def compare_with_v1(test: pd.DataFrame, new_pred: np.ndarray, baseline: np.ndarray):
    if not config.MODEL_V1_FILE.is_file():
        return None
    subset = (~test["current_is_origin"].astype(bool)).to_numpy()
    if subset.sum() < 50:
        return None
    try:
        v1 = joblib.load(config.MODEL_V1_FILE)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            v1_pred = np.asarray(v1.predict(v1_inputs(test.loc[subset])), dtype=float)
    except Exception as exc:  # incompatible library version etc.
        return {"error": f"v1 model could not be scored: {exc}"}
    y = test.loc[subset, "target_delay"].to_numpy(dtype=float)
    return {
        "note": (
            "Same test rows for all three. Non-origin pairs only (v1 cannot use an origin departure delay). "
            "v1 was trained on the older, uncleaned data and fills missing inputs with medians."
        ),
        "test_day": str(test["pred_date"].iloc[0]),
        "rows": int(subset.sum()),
        "v1_original": regression_metrics(y, v1_pred),
        "v2_new_model": regression_metrics(y, new_pred[subset]),
        "carry_forward": regression_metrics(y, baseline[subset]),
    }


# --------------------------------------------------------------------------
# Date-wise evaluation
# --------------------------------------------------------------------------
def run_date_wise_evaluation(pairs: pd.DataFrame, verbose: bool = True):
    valid = pairs[pairs["valid_for_training"]].copy()
    valid["pred_date"] = valid["t_pred"].dt.tz_convert(config.TIMEZONE).dt.date
    dates = sorted(valid["pred_date"].unique())

    fold_rows, oof_frames, horizon_parts = [], [], []
    v1_result = None
    pooled = {name: [] for name in list(VARIANTS) + ["carry_forward", "carry_forward_plus_mean_change"]}
    pooled_y, pooled_groups, pooled_dates = [], [], []

    for d in dates[1:]:
        cutoff = pd.Timestamp(d).tz_localize(config.TIMEZONE)
        train = valid[valid["t_target"] < cutoff]
        test = valid[valid["pred_date"] == d]
        if len(train) < 500 or len(test) < 50:
            if verbose:
                print(f"  skipping {d}: train={len(train)} test={len(test)}")
            continue
        y = test["target_delay"].to_numpy(dtype=float)
        current = test["current_station_delay"].to_numpy(dtype=float)
        mean_change = float(train["delay_change"].mean())
        predictions = {
            "carry_forward": current,
            "carry_forward_plus_mean_change": current + mean_change,
        }
        primary_model = None
        for name, (use_weather, mode) in VARIANTS.items():
            feature_lists = get_feature_lists(use_weather)
            model = fit_model(train, feature_lists, mode)
            predictions[name] = predict_next_delay(model, test, feature_lists, mode)
            if name == PRIMARY:
                primary_model = model
            if verbose:
                print(f"  {d}: fitted {name} on {len(train):,} pairs")

        for name, pred in predictions.items():
            row = {"test_day": str(d), "method": name, "train_pairs": int(len(train))}
            row.update(regression_metrics(y, pred))
            fold_rows.append(row)
            pooled[name].append(pred)
        pooled_y.append(y)
        pooled_groups.extend(zip(test["train_number"], test["start_date"].astype(str)))
        pooled_dates.extend([str(d)] * len(test))

        oof_frames.append(pd.DataFrame({
            "fold_test_day": str(d),
            "train_number": test["train_number"].to_numpy(),
            "start_date": test["start_date"].astype(str).to_numpy(),
            "station_code": test["station_code"].to_numpy(),
            "next_station_code": test["next_station_code"].to_numpy(),
            "current_station_delay_min": current,
            "actual_next_delay_min": y,
            "predicted_next_delay_min": predictions[PRIMARY],
            "carry_forward_delay_min": current,
        }))

        # multi-step (chained) accuracy with the primary model on this fold
        fl = get_feature_lists(VARIANTS[PRIMARY][0])
        starts = test[JOURNEY_KEY + ["_pos", "current_station_delay", "previous_station_delay"]]
        pred_h, actual_h, _ = rollout(pairs, starts, primary_model, fl, config.EVALUATION_HORIZON, "delta")
        for h in range(config.EVALUATION_HORIZON):
            ok = np.isfinite(pred_h[:, h]) & np.isfinite(actual_h[:, h])
            if ok.sum() == 0:
                continue
            horizon_parts.append(pd.DataFrame({
                "test_day": str(d), "horizon": h + 1,
                "actual": actual_h[ok, h], "model": pred_h[ok, h], "carry_forward": current[ok],
            }))

        if d == dates[-1]:
            v1_result = compare_with_v1(test.assign(pred_date=d), predictions[PRIMARY], predictions["carry_forward"])

    if not pooled_y:
        raise RuntimeError("Not enough dated data to run a date-wise evaluation.")

    y_all = np.concatenate(pooled_y)
    pooled_pred = {name: np.concatenate(parts) for name, parts in pooled.items()}
    pooled_metrics = {name: regression_metrics(y_all, pred) for name, pred in pooled_pred.items()}
    bootstrap = {
        name: paired_bootstrap(y_all, pooled_pred["carry_forward"], pooled_pred[name], pooled_groups)
        for name in VARIANTS
    }
    horizons = []
    if horizon_parts:
        hp = pd.concat(horizon_parts, ignore_index=True)
        for h, part in hp.groupby("horizon"):
            m = regression_metrics(part["actual"], part["model"])
            c = regression_metrics(part["actual"], part["carry_forward"])
            horizons.append({
                "horizon": int(h), "n": m["n"],
                "model_mae": m["mae"], "carry_forward_mae": c["mae"],
                "model_rmse": m["rmse"], "carry_forward_rmse": c["rmse"],
                "model_r2": m["r2"], "carry_forward_r2": c["r2"],
            })

    results = {
        "test_days": [str(d) for d in dates[1:] if any(r["test_day"] == str(d) for r in fold_rows)],
        "folds": fold_rows,
        "pooled": pooled_metrics,
        "bootstrap_vs_carry_forward": bootstrap,
        "verdict": verdict_from_bootstrap(bootstrap[PRIMARY], len({r["test_day"] for r in fold_rows})),
        "horizons": horizons,
        "v1_comparison": v1_result,
    }
    oof = pd.concat(oof_frames, ignore_index=True)
    return results, oof


# --------------------------------------------------------------------------
# Final model and artefacts
# --------------------------------------------------------------------------
def grouped_importance(pipeline: Pipeline, feature_lists) -> tuple[pd.DataFrame, pd.DataFrame]:
    preprocessor = pipeline.named_steps["preprocessor"]
    importances = pipeline.named_steps["regressor"].feature_importances_
    names = preprocessor.get_feature_names_out()
    detailed = pd.DataFrame({"feature": names, "importance": importances}).sort_values(
        "importance", ascending=False
    )
    categorical, numeric = feature_lists
    group_of = {}
    for name in names:
        kind, _, rest = name.partition("__")
        if kind == "num":
            group_of[name] = rest
        else:
            group_of[name] = max(
                (c for c in categorical if rest.startswith(c + "_")), key=len, default=rest
            )
    grouped = (
        detailed.assign(feature_group=detailed["feature"].map(group_of))
        .groupby("feature_group", as_index=False)["importance"].sum()
        .sort_values("importance", ascending=False)
    )
    return detailed, grouped


def ensure_v1_backup():
    """Keep the original model as models/railpulse_model_v1.pkl (never overwritten)."""
    if config.MODEL_FILE.is_file() and not config.MODEL_V1_FILE.is_file():
        shutil.copy2(config.MODEL_FILE, config.MODEL_V1_FILE)
        return True
    return False


def main():
    print("RailPulse model training (date-wise evaluation + final model)")
    stops, build_report = fe.load_stop_features()
    pairs = build_pair_frame(stops)
    valid = pairs[pairs["valid_for_training"]]
    print(f"  Pair rows: {len(pairs):,}   valid for training: {len(valid):,}")

    results, oof = run_date_wise_evaluation(pairs)

    # ----- final model on all valid pairs
    feature_lists = get_feature_lists(VARIANTS[PRIMARY][0])
    final = fit_model(valid, feature_lists, "delta")
    detailed, grouped = grouped_importance(final, feature_lists)

    ensure_dir(config.MODELS_DIR)
    ensure_dir(config.REPORTS_DIR)
    ensure_v1_backup()
    for path in (config.MODEL_FILE, config.MODEL_METADATA_FILE, config.EVALUATION_FILE,
                 config.EVALUATION_FOLDS_FILE, config.HORIZON_EVALUATION_FILE, config.PREDICTIONS_FILE,
                 config.FEATURE_IMPORTANCE_FILE, config.FEATURE_IMPORTANCE_GROUPED_FILE):
        backup_file(path)
    joblib.dump(final, config.MODEL_FILE)

    dates = sorted(valid["t_pred"].dt.tz_convert(config.TIMEZONE).dt.date.unique())
    metadata = {
        "model_version": config.MODEL_VERSION,
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "algorithm": "RandomForestRegressor (same hyper-parameters as v1)",
        "hyperparameters": {k: v for k, v in config.RF_PARAMS.items()},
        "target_mode": "delta",
        "target_description": (
            "Change in arrival delay between the current stop and the next consecutive scheduled stop. "
            "Predicted next delay = current delay + predicted change."
        ),
        "features": {"categorical": feature_lists[0], "numeric": feature_lists[1]},
        "missing_value_policy": {
            "sentinel": config.MISSING_SENTINEL,
            "current_delay": "never imputed - prediction is refused when it is not observed",
            "other_numeric": "explicit sentinel + *_missing indicator (previous delay, weather)",
            "categorical": "'Unknown'",
        },
        "excluded_features": {
            "holiday_flag": "calendar is empty (constant 0) - kept in the data, not used",
            "weekend_flag": "only one (partial) Saturday in the data - effect cannot be learned",
            "leakage_guard": sorted(FORBIDDEN_FEATURES),
        },
        "training": {
            "pairs": int(len(valid)),
            "journeys": int(valid.groupby(JOURNEY_KEY).ngroups),
            "first_day": str(dates[0]), "last_day": str(dates[-1]),
            "note": "Final model uses all four days; it has no untouched hold-out (see evaluation).",
        },
        "library_versions": {
            "scikit-learn": sklearn.__version__, "pandas": pd.__version__,
            "numpy": np.__version__, "python": platform.python_version(),
        },
        "weather": build_report["weather"],
        "evaluation": {
            "design": (
                "Rolling-origin by day. For test day D: train on pairs whose target was recorded before "
                "D 00:00 IST, test on pairs observed on D. Model, baseline and ablations use identical rows."
            ),
            "test_days": results["test_days"],
            "pooled": results["pooled"],
            "bootstrap_vs_carry_forward": results["bootstrap_vs_carry_forward"],
            "verdict": results["verdict"],
            "horizons": results["horizons"],
            "v1_comparison": results["v1_comparison"],
        },
        "limitations": [
            "Only four days of data (7-10 Oct 2026); the last day is partial. Results cannot be generalised "
            "to other days, seasons or years.",
            "Archive weather is used in training; live use needs a forecast, which will differ.",
            "Steps after the first are chained from the model's own predictions and are less reliable.",
            "No yearly or seasonal pattern can be learned from this data.",
        ],
    }
    config.MODEL_METADATA_FILE.write_text(json.dumps(to_jsonable(metadata), indent=2), encoding="utf-8")
    config.EVALUATION_FILE.write_text(json.dumps(to_jsonable(results), indent=2), encoding="utf-8")
    pd.DataFrame(results["folds"]).to_csv(config.EVALUATION_FOLDS_FILE, index=False)
    pd.DataFrame(results["horizons"]).to_csv(config.HORIZON_EVALUATION_FILE, index=False)
    oof.to_csv(config.PREDICTIONS_FILE, index=False)
    detailed.to_csv(config.FEATURE_IMPORTANCE_FILE, index=False)
    grouped.to_csv(config.FEATURE_IMPORTANCE_GROUPED_FILE, index=False)

    print("\nDATE-WISE EVALUATION (same test rows for every method)")
    table = pd.DataFrame(results["pooled"]).T[["n", "mae", "rmse", "r2"]]
    print(table.round(3).to_string())
    print("\nVerdict:", results["verdict"]["text"])
    print("\nSaved model:", config.MODEL_FILE)
    print("Saved metadata:", config.MODEL_METADATA_FILE)


if __name__ == "__main__":
    main()
