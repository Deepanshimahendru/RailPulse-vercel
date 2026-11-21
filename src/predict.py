"""Prediction entry points (library + small CLI).

Library
    ``predict_pairs(pairs, bundle)``  -> DataFrame with one row per pair, ``status`` and predictions.
    Rows whose current delay was not observed get status ``unavailable`` - they are NOT imputed.

CLI (historical replay of one recorded journey)
    python -m src.predict --train 12345 --date 2026-10-09 [--as-of-seq 10]
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from src.services import prediction_service as ps
from src.utils.features import predict_next_delay


def predict_pairs(pairs: pd.DataFrame, bundle: "ps.ModelBundle") -> pd.DataFrame:
    """Predict next-station delay for pair rows (see ``features.build_pair_frame``)."""
    out = pairs.copy()
    ok = out["current_delay_observed"].fillna(False).astype(bool) & out["next_has_scheduled_arrival"].fillna(False).astype(bool)
    out["status"] = np.where(ok, "ok", "unavailable")
    out["predicted_delay_min"] = np.nan
    if ok.any():
        out.loc[ok, "predicted_delay_min"] = predict_next_delay(
            bundle.model, out.loc[ok], bundle.feature_lists, bundle.target_mode
        )
    out["predicted_arrival"] = out["next_scheduled_arrival"] + pd.to_timedelta(out["predicted_delay_min"], unit="m")
    return out


def main():
    from src.services import train_service
    parser = argparse.ArgumentParser(description="Replay a prediction for one historical journey.")
    parser.add_argument("--train", required=True)
    parser.add_argument("--date", required=True, help="journey start date YYYY-MM-DD")
    parser.add_argument("--as-of-seq", type=int, default=None, help="route position of the last known station")
    args = parser.parse_args()

    data = train_service.load_historical()
    start = pd.to_datetime(args.date).date()
    journey = train_service.get_journey(data["stops"], args.train, start)
    if journey.empty:
        raise SystemExit("No such journey in the historical data.")
    result = ps.predict_journey(
        journey, ps.load_bundle(), as_of_pos=args.as_of_seq, station_profile=data["profile"],
        history_days=data["history_days"], include_hindsight=True,
    )
    if result.status != "ok":
        raise SystemExit(f"No prediction: {result.reason}")
    print(f"Last known: {result.as_of['station_name']}  delay {result.as_of['delay_min']:.0f} min")
    cols = [c for c in ["step", "station_code", "scheduled_arrival", "predicted_arrival", "predicted_delay_min",
                        "recorded_actual_delay_min", "basis"] if c in result.upcoming.columns]
    print(result.upcoming[cols].to_string(index=False))


if __name__ == "__main__":
    main()
