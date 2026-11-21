"""Next-station delay prediction engine.

* ``rollout`` is the single roll-forward routine. It is used by the date-wise evaluation
  AND by the live engine, so what is evaluated is what runs.
* Step 1 starts from an *observed* delay. Later steps are *chained* from the model's own
  earlier predictions and are labelled as such.
* If the current delay is not observed, no prediction is made (never imputed).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.analytics import delay_analysis
from src.utils import config
from src.utils.features import (
    JOURNEY_KEY,
    build_pair_frame,
    get_feature_lists,
    predict_next_delay,
    refresh_derived,
)


# --------------------------------------------------------------------------
# Model loading
# --------------------------------------------------------------------------
@dataclass
class ModelBundle:
    model: object
    feature_lists: tuple
    target_mode: str = "delta"
    metadata: dict = field(default_factory=dict)


def load_metadata(path=None) -> dict | None:
    path = Path(path or config.MODEL_METADATA_FILE)
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def load_bundle(model_path=None, metadata_path=None) -> ModelBundle:
    """Load the trained model together with the exact feature lists it was trained on."""
    model_path = Path(model_path or config.MODEL_FILE)
    if not model_path.is_file():
        raise FileNotFoundError(f"Trained model not found: {model_path}")
    metadata = load_metadata(metadata_path)
    if metadata is None:
        raise FileNotFoundError(
            "models/model_metadata.json is missing. Run `python -m src.model_training` to create the model and its metadata."
        )
    features = metadata["features"]
    return ModelBundle(
        model=joblib.load(model_path),
        feature_lists=(list(features["categorical"]), list(features["numeric"])),
        target_mode=metadata.get("target_mode", "delta"),
        metadata=metadata,
    )


# --------------------------------------------------------------------------
# Roll-forward
# --------------------------------------------------------------------------
def rollout(pairs, starts, model, feature_lists, horizon, target_mode="delta", return_rows=False):
    """Predict ``horizon`` consecutive next-station delays for each start row.

    ``starts`` needs JOURNEY_KEY, ``_pos``, ``current_station_delay`` (observed) and
    ``previous_station_delay``. Step 1 uses those observed values; step k>=2 uses the model's
    own previous predictions as the current/previous delay.

    Returns ``(pred, actual, rows)`` with arrays of shape (n_starts, horizon). ``actual``
    holds the recorded delay at the predicted stop when the table has it (else NaN).
    """
    keys = JOURNEY_KEY
    base = starts[keys + ["_pos"]].reset_index(drop=True)
    n = len(base)
    start_current = starts["current_station_delay"].to_numpy(dtype=float)
    start_previous = starts["previous_station_delay"].to_numpy(dtype=float)
    pred = np.full((n, horizon), np.nan)
    actual = np.full((n, horizon), np.nan)
    alive = np.isfinite(start_current)
    rows_out = []

    lookup = pairs.drop_duplicates(keys + ["_pos"])
    for step in range(1, horizon + 1):
        look = base.copy()
        look["_pos"] = look["_pos"] + (step - 1)
        rows = look.merge(lookup, on=keys + ["_pos"], how="left")
        exists = rows["station_code"].notna().to_numpy()
        has_schedule = (
            rows["next_has_scheduled_arrival"].fillna(False).astype(bool).to_numpy()
            & rows["schedule_ok"].fillna(False).astype(bool).to_numpy()
        )
        alive = alive & exists & has_schedule
        if step == 1:
            current, previous = start_current, start_previous
        else:
            current = pred[:, step - 2]
            previous = start_current if step == 2 else pred[:, step - 3]
        rows["current_station_delay"] = current
        rows["previous_station_delay"] = previous
        refresh_derived(rows)
        mask = alive & np.isfinite(current)
        if mask.any():
            sub = rows.loc[mask]
            pred[mask, step - 1] = predict_next_delay(model, sub, feature_lists, target_mode)
        actual[:, step - 1] = pd.to_numeric(rows["target_delay"], errors="coerce").to_numpy(dtype=float)
        alive = alive & np.isfinite(pred[:, step - 1])
        if return_rows:
            rows_out.append(rows)
    return pred, actual, (rows_out if return_rows else None)


# --------------------------------------------------------------------------
# Journey-level helpers
# --------------------------------------------------------------------------
def observed_positions(journey: pd.DataFrame) -> pd.DataFrame:
    """Scheduled stops where the train's delay was observed (candidates for 'last known station')."""
    s = journey[journey["route_pos"].notna()].copy()
    origin = s["is_origin"].astype(bool)
    s["observed_delay"] = np.where(origin, s["departure_delay_min"], s["arrival_delay_min"])
    s = s[s["observed_delay"].notna()]
    last_pos = journey.loc[journey["route_pos"].notna(), "route_pos"].max()
    return s[s["route_pos"] < last_pos].sort_values("route_pos")


def last_observed_pos(journey: pd.DataFrame):
    observed = observed_positions(journey)
    if observed.empty:
        return None
    return int(observed["route_pos"].max())


def mask_future_actuals(journey: pd.DataFrame, as_of_pos: int) -> pd.DataFrame:
    """Hide everything recorded after the chosen 'last known' stop (used for honest replay)."""
    out = journey.copy()
    pos = out["route_pos"]
    after = pos.notna() & (pos > as_of_pos)
    unscheduled = pos.isna()
    at = pos.notna() & (pos == as_of_pos) & ~out["is_origin"].astype(bool)
    for col in ("actual_arrival", "actual_departure"):
        out.loc[after | unscheduled, col] = pd.NaT
    out.loc[at, "actual_departure"] = pd.NaT
    for col in ("arrival_delay_min", "departure_delay_min"):
        out.loc[after | unscheduled, col] = np.nan
    out.loc[at, "departure_delay_min"] = np.nan
    return out


@dataclass
class PredictionResult:
    status: str                       # "ok" | "unavailable"
    reason: str = ""
    source: str = "historical_replay"  # or "operational"
    weather_source: str = "archive_observed"
    as_of: dict = field(default_factory=dict)
    upcoming: pd.DataFrame = field(default_factory=pd.DataFrame)
    notes: list = field(default_factory=list)


def _unavailable(reason, source, weather_source) -> PredictionResult:
    return PredictionResult(status="unavailable", reason=reason, source=source, weather_source=weather_source)


def predict_journey(
    journey: pd.DataFrame,
    bundle: ModelBundle,
    as_of_pos: int | None = None,
    source: str = "historical_replay",
    weather_source: str = "archive_observed",
    station_profile: pd.DataFrame | None = None,
    history_days: int | None = None,
    include_hindsight: bool = False,
) -> PredictionResult:
    """Predict arrival delay/time at every upcoming scheduled stop of one journey."""
    j = journey.sort_values("seq", kind="mergesort").reset_index(drop=True)
    if as_of_pos is None:
        as_of_pos = last_observed_pos(j)
    if as_of_pos is None:
        return _unavailable(
            "No actual running information is available for this journey, so a reliable "
            "current-condition prediction cannot be made.",
            source, weather_source,
        )

    masked = mask_future_actuals(j, int(as_of_pos))
    pairs = build_pair_frame(masked)
    start = pairs[pairs["_pos"] == int(as_of_pos)]
    if start.empty:
        return _unavailable(
            "The selected station is the last scheduled stop; there is no upcoming station to predict.",
            source, weather_source,
        )
    row0 = start.iloc[0]
    if not bool(row0["current_delay_observed"]):
        return _unavailable(
            "The delay at the selected station was not recorded, so a reliable prediction cannot be made "
            "(the missing delay is not estimated).",
            source, weather_source,
        )

    remaining = int(pairs["_pos"].max() - int(as_of_pos) + 1)
    horizon = max(1, min(config.MAX_PREDICTION_HORIZON, remaining))
    starts = start[JOURNEY_KEY + ["_pos", "current_station_delay", "previous_station_delay"]]
    pred, _, frames = rollout(
        pairs, starts, bundle.model, bundle.feature_lists, horizon, bundle.target_mode, return_rows=True
    )

    hindsight = None
    if include_hindsight:
        full = build_pair_frame(j)
        hindsight = full.set_index("_pos")

    profile_lookup = {}
    if station_profile is not None and len(station_profile):
        profile_lookup = station_profile.set_index("station_code").to_dict("index")

    current_delay = float(row0["current_station_delay"])
    records = []
    delay_before = current_delay
    notes = []
    for step in range(1, horizon + 1):
        value = pred[0, step - 1]
        frame = frames[step - 1].iloc[0]
        if not np.isfinite(value):
            if step == 1 or frame["station_code"] is None or pd.isna(frame["station_code"]):
                pass
            else:
                notes.append(
                    f"Prediction stops after step {step - 1}: the next stop has no published scheduled arrival."
                )
            break
        scheduled = frame["next_scheduled_arrival"]
        label = frame["next_station_name"] if isinstance(frame["next_station_name"], str) and frame["next_station_name"] else frame["next_station_code"]
        weather_missing = bool(frame["next_weather_missing"])
        alerts = delay_analysis.build_alerts(
            station_code=frame["next_station_code"],
            station_label=f"{label} ({frame['next_station_code']})",
            step=step,
            predicted_delay=float(value),
            delay_before=delay_before,
            precipitation=float(frame["next_precipitation"]) if pd.notna(frame["next_precipitation"]) else np.nan,
            wind_speed=float(frame["next_wind_speed"]) if pd.notna(frame["next_wind_speed"]) else np.nan,
            weather_missing=weather_missing,
            weather_source=weather_source,
            profile=profile_lookup.get(frame["next_station_code"]),
            history_days=history_days,
        )
        record = {
            "step": step,
            "route_pos": int(frame["next_route_pos"]),
            "seq": int(frame["next_seq"]),
            "station_code": frame["next_station_code"],
            "station_name": label,
            "scheduled_arrival": scheduled,
            "predicted_delay_min": float(value),
            "predicted_arrival": scheduled + pd.Timedelta(minutes=float(value)),
            "basis": "Last recorded delay" if step == 1 else "Chained from earlier prediction",
            "temperature": frame["next_temperature"],
            "precipitation": frame["next_precipitation"],
            "wind_speed": frame["next_wind_speed"],
            "weather_available": not weather_missing,
            "alerts": alerts,
            "has_alert": delay_analysis.has_flag(alerts),
        }
        if hindsight is not None:
            pos = int(as_of_pos) + step - 1
            if pos in hindsight.index:
                h = hindsight.loc[pos]
                record["recorded_actual_arrival"] = h["next_actual_arrival"]
                record["recorded_actual_delay_min"] = h["target_delay"]
        records.append(record)
        delay_before = float(value)

    upcoming = pd.DataFrame(records)
    if upcoming.empty:
        return _unavailable("The model could not produce a prediction for the upcoming stations.", source, weather_source)
    if include_hindsight and "recorded_actual_delay_min" in upcoming:
        upcoming["error_min"] = upcoming["predicted_delay_min"] - upcoming["recorded_actual_delay_min"]

    as_of = {
        "route_pos": int(as_of_pos),
        "station_code": row0["station_code"],
        "station_name": row0["station_name"] if isinstance(row0["station_name"], str) and row0["station_name"] else row0["station_code"],
        "scheduled_time": row0["scheduled_departure"] if bool(row0["is_origin"]) else row0["scheduled_arrival"],
        "actual_time": row0["observed_time"],
        "delay_min": current_delay,
        "is_origin": bool(row0["is_origin"]),
    }
    return PredictionResult(
        status="ok", source=source, weather_source=weather_source,
        as_of=as_of, upcoming=upcoming, notes=notes,
    )


def horizon_table(metadata: dict | None):
    """Evaluation of 1..k step predictions stored with the model (for honest display)."""
    if not metadata:
        return pd.DataFrame()
    rows = metadata.get("evaluation", {}).get("horizons", [])
    return pd.DataFrame(rows)
