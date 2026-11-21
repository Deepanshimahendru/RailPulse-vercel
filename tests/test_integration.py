"""Services working together: operational upload -> stored data -> prediction; weather; auth; real data."""
import io
import json

import numpy as np
import pandas as pd
import pytest

from src.analytics import delay_analysis
from src.analytics import historical_analysis as ha
from src.services import data_update_service as dus
from src.services import prediction_service as ps
from src.services import route_service, train_service, weather_service
from src.utils import config
from tests.conftest import make_journey_rows, to_stops


@pytest.fixture
def ops_paths(tmp_path, monkeypatch):
    base = tmp_path / "operational_data"
    monkeypatch.setattr(config, "OPERATIONAL_DIR", base)
    monkeypatch.setattr(config, "OPERATIONAL_INCOMING_DIR", base / "incoming")
    monkeypatch.setattr(config, "OPERATIONAL_STORE_FILE", base / "operational_records.csv")
    monkeypatch.setattr(config, "OPERATIONAL_META_FILE", base / "operational_meta.json")
    monkeypatch.setattr(config, "OPERATIONAL_BACKUP_DIR", tmp_path / "backup")
    monkeypatch.setattr(config, "TEMPLATE_DIR", tmp_path / "templates")
    monkeypatch.setattr(config, "OPERATIONAL_TEMPLATE_FILE", tmp_path / "templates" / "t.csv")
    return base


def csv_frame(rows):
    return pd.DataFrame(rows).astype(str).replace("None", "")


# ---------------------------------------------------------------- validation
def test_template_passes_its_own_validation():
    clean, report = dus.validate_operational_csv(pd.read_csv(io.StringIO(dus.template_csv()), dtype=str, keep_default_na=False))
    assert report["ok"] and report["rows_valid"] == 3


def test_missing_required_column_is_rejected():
    raw = csv_frame(make_journey_rows()).drop(columns=["actual_arrival"])
    clean, report = dus.validate_operational_csv(raw)
    assert clean is None and "actual_arrival" in report["errors"][0]


def test_future_actual_time_is_rejected():
    rows = make_journey_rows()
    rows[1]["actual_arrival"] = "2999-01-01 10:00"
    clean, report = dus.validate_operational_csv(csv_frame(rows))
    assert clean is None and any(("future" in e or "invalid" in e) for e in report["errors"])


def test_bad_key_rows_dropped_and_duplicates_resolved():
    rows = make_journey_rows()
    rows.append(dict(rows[2], data_updated_at="2026-10-02 10:00", actual_arrival="2026-10-01 07:40"))
    bad = dict(rows[0], seq="x")
    clean, report = dus.validate_operational_csv(csv_frame(rows + [bad]))
    assert report["ok"] and report["rows_valid"] == 6 and report["rows_dropped"] == 2
    kept = clean[clean["seq"] == 3].iloc[0]
    assert kept["actual_arrival"].strftime("%H:%M") == "07:40"      # later data_updated_at wins
    assert any("dropped" in w for w in report["warnings"]) and any("latest data_updated_at" in w for w in report["warnings"])


def test_empty_file_rejected():
    clean, report = dus.validate_operational_csv(pd.DataFrame(columns=dus.REQUIRED_COLUMNS))
    assert clean is None and report["errors"]


# ------------------------------------------------------------------- storage
def test_upload_merge_replace_and_backup(ops_paths):
    first, _ = dus.validate_operational_csv(csv_frame(make_journey_rows(delays=(5, 8, None, None, None, None))))
    meta = dus.apply_upload(first, "../evil name.csv")
    assert meta["rows_in_store"] == 6 and ".." not in meta["last_file"]
    assert not any(p.name.startswith("..") for p in config.OPERATIONAL_INCOMING_DIR.iterdir())

    newer_rows = make_journey_rows(delays=(5, 8, 12, 15, None, None))
    for r in newer_rows:
        r["data_updated_at"] = "2026-10-02 01:00"
    second, _ = dus.validate_operational_csv(csv_frame(newer_rows))
    meta = dus.apply_upload(second, "b.csv", "merge")
    assert meta["rows_in_store"] == 6
    assert any(config.OPERATIONAL_BACKUP_DIR.iterdir())              # previous store was backed up

    stops = dus.load_operational_stops()
    assert stops["arrival_delay_min"].notna().sum() == 3             # stops 2,3,4 (origin has departure only)
    assert stops["temperature"].isna().all()                         # weather is never invented

    assert dus.clear_store() and dus.load_operational_stops() is None
    assert not config.OPERATIONAL_META_FILE.exists()


def test_operational_upload_to_prediction(ops_paths, tiny_bundle):
    clean, _ = dus.validate_operational_csv(csv_frame(make_journey_rows(delays=(5, 8, 12, None, None, None))))
    dus.apply_upload(clean, "ops.csv")
    stops = dus.load_operational_stops()
    catalog = train_service.build_catalog(stops)
    assert catalog["train_number"].tolist() == ["10001"]
    assert len(train_service.search_catalog(catalog, "test exp")) == 1
    assert train_service.search_catalog(catalog, "zzz").empty
    journey = train_service.get_journey(stops, "10001", train_service.journey_dates(stops, "10001")[0])
    result = ps.predict_journey(journey, tiny_bundle, source="operational", weather_source="none")
    assert result.status == "ok" and len(result.upcoming) == 3


# ---------------------------------------------------------------------- route
def test_route_table_roles_and_gaps():
    journey = to_stops(make_journey_rows(delays=(5, 8, None, 15, None, None)))
    route = route_service.build_route_table(journey)
    assert list(route["role"]) == ["Origin", "Intermediate", "Intermediate", "Intermediate", "Intermediate", "Destination"]
    summary = route_service.route_summary(route)
    assert summary["stations"] == 6 and summary["recorded_stations"] == 3 and summary["unrecorded_stations"] == 3



def test_repeated_station_visits_get_unique_history_chart_labels():
    rows = make_journey_rows(date="2026-10-01", delays=(5, 8, 12, 15, 9, 3))
    rows[3]["station_code"] = rows[1]["station_code"]  # same station appears again later in route
    stops = to_stops(rows)
    history = ha.train_station_history(stops, "10001", 2026)
    assert history["stop_label"].is_unique
    assert history["stop_label"].tolist()[1] == "BBB"
    assert history["stop_label"].tolist()[3] == "BBB (visit 2)"
    assert len(ha.station_order(history)) == len(history)

def test_historical_analysis_has_no_trend_claims():
    stops = pd.concat([
        to_stops(make_journey_rows(date="2026-10-01", delays=(5, 8, 12, 15, 9, 3))),
        to_stops(make_journey_rows(date="2026-10-02", delays=(1, 2, 3, 4, 5, 6))),
    ], ignore_index=True)
    history = ha.train_station_history(stops, "10001", 2026)
    assert history["start_date"].nunique() == 2
    summary = ha.station_summary(history)
    assert list(summary["station"]) == ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF"]
    assert "cannot be drawn" in ha.coverage_text(stops)


# -------------------------------------------------------------------- weather
def test_forecast_failure_leaves_weather_missing(monkeypatch):
    monkeypatch.setenv(config.LIVE_WEATHER_ENV, "1")
    journey = to_stops(make_journey_rows())

    def boom(url):
        raise OSError("offline")

    coords = {c: (10.0, 76.0) for c in journey["station_code"]}
    out, status = weather_service.attach_forecast_weather(journey, coords=coords, fetcher=boom)
    assert out["temperature"].isna().all() and (out["arr_weather_missing"] == 1).all()
    assert status["available"] == 0 and len(status["failed"]) == 6


def test_forecast_success_fills_only_matching_hours(monkeypatch):
    monkeypatch.setenv(config.LIVE_WEATHER_ENV, "1")
    journey = to_stops(make_journey_rows())
    hours = pd.date_range("2026-10-01 00:00", periods=8, freq="h")
    payload = {"hourly": {
        "time": [h.strftime("%Y-%m-%dT%H:%M") for h in hours],
        "temperature_2m": [25.0] * 8, "relative_humidity_2m": [60] * 8,
        "precipitation": [3.0] * 8, "wind_speed_10m": [999.0] * 8,   # 999 is implausible -> must become missing
    }}
    coords = {c: (10.0, 76.0) for c in journey["station_code"]}
    out, status = weather_service.attach_forecast_weather(journey, coords=coords, fetcher=lambda url: payload)
    assert status["available"] == 6
    early = out[out["scheduled_arrival"].dt.hour < 8].dropna(subset=["scheduled_arrival"])
    assert (early["arr_temperature"] == 25.0).all()
    assert out["arr_wind_speed"].isna().all()
    late = out[out["scheduled_arrival"].dt.hour >= 8]
    assert late["arr_temperature"].isna().all()                      # outside the forecast window -> missing


def test_forecast_switch_off(monkeypatch):
    monkeypatch.setenv(config.LIVE_WEATHER_ENV, "0")
    out, status = weather_service.attach_forecast_weather(to_stops(make_journey_rows()))
    assert status["enabled"] is False and out["arr_temperature"].isna().all()


# --------------------------------------------------------------------- alerts
def test_alert_wording_separates_observed_from_possible():
    alerts = delay_analysis.build_alerts(
        station_code="XXX", station_label="X (XXX)", step=1, predicted_delay=40.0, delay_before=10.0,
        precipitation=5.0, wind_speed=40.0, weather_missing=False, weather_source="archive_observed",
        profile={"high_delay": True, "median_delay": 33.0, "n_obs": 50}, history_days=4,
    )
    kinds = [a["kind"] for a in alerts]
    assert "observed" in kinds and "possible" in kinds and "model" in kinds
    for a in alerts:
        if a["kind"] == "possible":
            assert "cause" in a["text"].lower()
        assert "caused by" not in a["text"].lower() and "because of" not in a["text"].lower()


def test_missing_weather_gives_info_not_flag():
    alerts = delay_analysis.build_alerts(
        station_code="XXX", station_label="X (XXX)", step=1, predicted_delay=5.0, delay_before=4.0,
        precipitation=np.nan, wind_speed=np.nan, weather_missing=True, weather_source="none", profile=None)
    assert [a["kind"] for a in alerts] == ["info"] and not delay_analysis.has_flag(alerts)


# ----------------------------------------------------------------------- auth
def test_password_hash_roundtrip_and_salt():
    h1, h2 = dus.hash_password("a long password!"), dus.hash_password("a long password!")
    assert h1 != h2 and dus.verify_password("a long password!", h1) and not dus.verify_password("nope", h1)
    assert not dus.verify_password("x", "garbage")
    assert "a long password" not in h1


def test_authenticate_uses_environment_only(monkeypatch):
    monkeypatch.delenv(config.ADMIN_USER_ENV, raising=False)
    monkeypatch.delenv(config.ADMIN_PASSWORD_HASH_ENV, raising=False)
    ok, msg = dus.authenticate("admin", "whatever")
    assert not ok and "not configured" in msg
    monkeypatch.setenv(config.ADMIN_USER_ENV, "railadmin")
    monkeypatch.setenv(config.ADMIN_PASSWORD_HASH_ENV, dus.hash_password("s3cret-pass-phrase", iterations=1000))
    assert dus.authenticate("railadmin", "s3cret-pass-phrase")[0]
    assert not dus.authenticate("railadmin", "wrong")[0]
    assert not dus.authenticate("other", "s3cret-pass-phrase")[0]


def test_login_throttle(monkeypatch):
    monkeypatch.setenv(config.ADMIN_USER_ENV, "u")
    monkeypatch.setenv(config.ADMIN_PASSWORD_HASH_ENV, dus.hash_password("right-password", iterations=1000))
    now = [0.0]
    throttle = dus.LoginThrottle(max_attempts=3, window=60, clock=lambda: now[0])
    for _ in range(3):
        assert not dus.authenticate("u", "bad", throttle)[0]
    ok, msg = dus.authenticate("u", "right-password", throttle)
    assert not ok and "Too many" in msg
    now[0] = 120.0
    assert dus.authenticate("u", "right-password", throttle)[0]


def test_no_hardcoded_credentials_in_source():
    from pathlib import Path
    text = (Path(config.BASE_DIR) / "app" / "dashboard.py").read_text(encoding="utf-8") + \
        (Path(config.BASE_DIR) / "src" / "services" / "data_update_service.py").read_text(encoding="utf-8")
    assert "sha256(" not in text.replace("pbkdf2", "")  # no unsalted SHA-256 login
    assert "admin123" not in text


# ------------------------------------------------------------ real data / app
def _real_data_or_skip():
    try:
        return train_service.load_historical()
    except Exception as exc:
        pytest.skip(f"Real data not loadable here: {exc}")


def test_real_data_end_to_end():
    data = _real_data_or_skip()
    bundle = ps.load_bundle()
    stops, catalog = data["stops"], data["catalog"]
    assert len(stops) > 60000 and catalog["train_number"].is_unique
    row = catalog.sort_values("max_stations").iloc[-1]
    journey = train_service.get_journey(stops, row["train_number"], train_service.journey_dates(stops, row["train_number"])[0])
    result = ps.predict_journey(journey, bundle, as_of_pos=3, station_profile=data["profile"],
                                history_days=data["history_days"], include_hindsight=True)
    assert result.status == "ok" and result.upcoming["predicted_delay_min"].notna().all()
    assert (result.upcoming["step"] == np.arange(1, len(result.upcoming) + 1)).all()


def test_model_metadata_matches_feature_lists():
    meta = ps.load_metadata()
    if meta is None:
        pytest.skip("model not trained")
    from src.utils.features import get_feature_lists
    cat, num = get_feature_lists()
    assert meta["features"]["categorical"] == cat and meta["features"]["numeric"] == num
    assert meta["evaluation"]["verdict"]["text"]


def test_streamlit_app_runs_headless():
    pytest.importorskip("streamlit")
    pytest.importorskip("plotly")
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(config.BASE_DIR / "app" / "dashboard.py"), default_timeout=120)
    app.run()
    assert not app.exception, app.exception
    app.session_state["page"] = "Reports"
    app.run()
    assert not app.exception, app.exception
