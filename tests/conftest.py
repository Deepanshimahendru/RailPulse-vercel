"""Shared helpers: synthetic journeys (never shipped as data) and a tiny model."""
import numpy as np
import pandas as pd
import pytest

from src import feature_engineering as fe
from src.services import data_update_service as dus
from src.services import prediction_service as ps
from src.utils import config
from src.utils.features import build_pair_frame, get_feature_lists

IST = "Asia/Kolkata"
STATIONS = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF"]


def make_journey_rows(train="10001", date="2026-10-01", delays=(5, 8, 12, None, None, None), nstops=6, start_hour=6):
    """Operational-format rows. ``delays[i]`` = arrival delay at stop i (None = not recorded)."""
    rows = []
    base = pd.Timestamp(f"{date} {start_hour:02d}:00")
    for i in range(nstops):
        sched = base + pd.Timedelta(minutes=45 * i)
        d = delays[i] if i < len(delays) else None
        arr_s = "" if i == 0 else sched.strftime("%Y-%m-%d %H:%M")
        dep_s = "" if i == nstops - 1 else (sched + pd.Timedelta(minutes=2)).strftime("%Y-%m-%d %H:%M")
        act_arr = "" if (d is None or i == 0) else (sched + pd.Timedelta(minutes=d)).strftime("%Y-%m-%d %H:%M")
        act_dep = ""
        if i == 0 and d is not None:
            act_dep = (sched + pd.Timedelta(minutes=2 + d)).strftime("%Y-%m-%d %H:%M")
        rows.append({
            "train_number": train, "train_name": "TEST EXPRESS", "start_date": date,
            "station_code": STATIONS[i], "station_name": f"Station {STATIONS[i]}", "seq": i + 1,
            "scheduled_arrival": arr_s, "actual_arrival": act_arr,
            "scheduled_departure": dep_s, "actual_departure": act_dep,
            "status": "running", "data_updated_at": f"{date} 23:00",
        })
    return rows


def to_stops(rows):
    raw = pd.DataFrame(rows).astype(str).replace("None", "")
    clean, report = dus.validate_operational_csv(raw)
    assert clean is not None, report
    stops, _ = fe.build_stop_features(dus.to_clean_stops(clean), weather=None, mapping=None, holiday=None)
    return stops


@pytest.fixture(scope="session")
def tiny_bundle():
    """A small model trained on synthetic journeys (tests use it only to check plumbing)."""
    rng = np.random.default_rng(0)
    frames = []
    for k in range(60):
        delays = np.cumsum(rng.normal(2, 5, 6)).round().astype(int).tolist()
        frames.append(to_stops(make_journey_rows(train=f"2{k:04d}", delays=delays)))
    stops = pd.concat(frames, ignore_index=True)
    pairs = build_pair_frame(stops)
    train = pairs[pairs["valid_for_training"]]
    from src.model_training import fit_model
    features = get_feature_lists()
    model = fit_model(train, features, "delta")
    return ps.ModelBundle(model=model, feature_lists=features, target_mode="delta", metadata={})
