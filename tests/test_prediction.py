"""Prediction engine: alignment, missing data, leakage guards, output."""
import numpy as np
import pandas as pd
import pytest

from src.services import prediction_service as ps
from src.utils import config
from src.utils.features import (
    FORBIDDEN_FEATURES, MissingCurrentDelayError, build_pair_frame, get_feature_lists, make_model_matrix,
)
from tests.conftest import make_journey_rows, to_stops


def test_pairs_link_consecutive_stops():
    stops = to_stops(make_journey_rows(delays=(5, 8, 12, 15, 9, 3)))
    pairs = build_pair_frame(stops)
    assert len(pairs) == 5
    assert list(pairs["station_code"]) == ["AAA", "BBB", "CCC", "DDD", "EEE"]
    assert list(pairs["next_station_code"]) == ["BBB", "CCC", "DDD", "EEE", "FFF"]
    # target is the NEXT stop's arrival delay, current is this stop's
    assert list(pairs["target_delay"]) == [8, 12, 15, 9, 3]
    assert list(pairs["current_station_delay"]) == [5, 8, 12, 15, 9]   # origin uses its departure delay


def test_next_station_features_come_from_next_stop():
    stops = to_stops(make_journey_rows(delays=(5, 8, 12, 15, 9, 3)))
    pairs = build_pair_frame(stops)
    row = pairs.iloc[1]                       # BBB -> CCC
    sched = stops.set_index("station_code")["scheduled_arrival"]
    assert row["next_scheduled_arrival"] == sched["CCC"]
    assert row["next_is_destination"] in (0, False)
    assert bool(pairs.iloc[-1]["next_is_destination"])


def test_current_delay_missing_is_refused_not_imputed():
    stops = to_stops(make_journey_rows(delays=(5, None, 12, 15, 9, 3)))
    pairs = build_pair_frame(stops)
    row = pairs[pairs["station_code"] == "BBB"]
    assert not bool(row["current_delay_observed"].iloc[0])
    with pytest.raises(MissingCurrentDelayError):
        make_model_matrix(row, get_feature_lists())


def test_no_leakage_columns_in_feature_lists():
    cat, num = get_feature_lists()
    assert not (set(cat) | set(num)) & FORBIDDEN_FEATURES
    for banned in ("target_delay", "next_actual_arrival", "status", "run_quality", "delay_change"):
        assert banned not in cat + num


def test_holiday_and_weekend_features_off_by_default():
    cat, num = get_feature_lists()
    assert "holiday_flag" not in num and "weekend_flag" not in num
    assert config.USE_HOLIDAY_FEATURE is False


def test_matrix_columns_are_identical_for_train_and_predict():
    stops = to_stops(make_journey_rows(delays=(5, 8, 12, 15, 9, 3)))
    pairs = build_pair_frame(stops)
    f = get_feature_lists()
    X = make_model_matrix(pairs[pairs["valid_for_prediction"]], f)
    assert list(X.columns) == f[0] + f[1]


def test_missing_weather_gets_flag_and_sentinel():
    stops = to_stops(make_journey_rows(delays=(5, 8, 12, 15, 9, 3)))
    pairs = build_pair_frame(stops)
    X = make_model_matrix(pairs[pairs["valid_for_prediction"]], get_feature_lists())
    assert (X["next_weather_missing"] == 1).all()
    assert (X["next_temperature"] == config.MISSING_SENTINEL).all()


def test_prediction_output_shape_and_labels(tiny_bundle):
    journey = to_stops(make_journey_rows(delays=(5, 8, 12, None, None, None)))
    result = ps.predict_journey(journey, tiny_bundle, weather_source="none", source="operational")
    assert result.status == "ok"
    assert result.as_of["station_code"] == "CCC"
    u = result.upcoming
    assert list(u["station_code"]) == ["DDD", "EEE", "FFF"]
    assert list(u["basis"]) == ["Last recorded delay", "Chained from earlier prediction", "Chained from earlier prediction"]
    assert np.isfinite(u["predicted_delay_min"]).all()
    expected = u["scheduled_arrival"] + pd.to_timedelta(u["predicted_delay_min"], unit="m")
    assert ((u["predicted_arrival"] - expected).abs() < pd.Timedelta(seconds=1)).all()


def test_no_running_info_means_no_prediction(tiny_bundle):
    journey = to_stops(make_journey_rows(delays=(None,) * 6))
    result = ps.predict_journey(journey, tiny_bundle, source="operational", weather_source="none")
    assert result.status == "unavailable"
    assert "cannot be made" in result.reason


def test_selected_station_without_delay_is_unavailable(tiny_bundle):
    journey = to_stops(make_journey_rows(delays=(5, None, 12, 15, 9, 3)))
    result = ps.predict_journey(journey, tiny_bundle, as_of_pos=2, source="operational", weather_source="none")
    assert result.status == "unavailable"


def test_last_station_has_nothing_to_predict(tiny_bundle):
    journey = to_stops(make_journey_rows(delays=(5, 8, 12, 15, 9, 3)))
    result = ps.predict_journey(journey, tiny_bundle, as_of_pos=6, weather_source="none")
    assert result.status == "unavailable"


def test_future_actuals_do_not_change_prediction(tiny_bundle):
    """Replay must not see anything recorded after the chosen station."""
    a = to_stops(make_journey_rows(delays=(5, 8, 12, 15, 9, 3)))
    b = to_stops(make_journey_rows(delays=(5, 8, 12, 90, 80, 70)))
    ra = ps.predict_journey(a, tiny_bundle, as_of_pos=3, weather_source="none")
    rb = ps.predict_journey(b, tiny_bundle, as_of_pos=3, weather_source="none")
    assert np.allclose(ra.upcoming["predicted_delay_min"], rb.upcoming["predicted_delay_min"])


def test_hindsight_columns_only_when_requested(tiny_bundle):
    j = to_stops(make_journey_rows(delays=(5, 8, 12, 15, 9, 3)))
    plain = ps.predict_journey(j, tiny_bundle, as_of_pos=3, weather_source="none")
    replay = ps.predict_journey(j, tiny_bundle, as_of_pos=3, weather_source="none", include_hindsight=True)
    assert "recorded_actual_delay_min" not in plain.upcoming.columns
    assert list(replay.upcoming["recorded_actual_delay_min"]) == [15, 9, 3]


def test_predict_pairs_marks_unavailable(tiny_bundle):
    from src.predict import predict_pairs
    stops = to_stops(make_journey_rows(delays=(5, None, 12, 15, 9, 3)))
    out = predict_pairs(build_pair_frame(stops), tiny_bundle)
    row = out[out["station_code"] == "BBB"].iloc[0]
    assert row["status"] == "unavailable" and np.isnan(row["predicted_delay_min"])
    assert (out[out["station_code"] == "CCC"]["status"] == "ok").all()
