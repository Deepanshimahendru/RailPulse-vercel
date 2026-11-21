"""RailPulse - Streamlit dashboard.

Run from the project root:   streamlit run app/dashboard.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

try:  # optional: read admin settings from a local .env file
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass

from app import components as ui
from app import styles
from src.analytics import historical_analysis as ha
from src.services import prediction_service as ps
from src.services import route_service, train_service, weather_service

st.set_page_config(page_title="RailPulse", page_icon="🚆", layout="wide")

PAGES = ["Home", "Check Your Train", "Reports"]


# --------------------------------------------------------------------------
# Cached loaders
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading historical data...")
def get_historical():
    return train_service.load_historical()


@st.cache_resource(show_spinner="Loading model...")
def get_bundle():
    return ps.load_bundle()




# --------------------------------------------------------------------------
# Layout
# --------------------------------------------------------------------------
def init_state():
    st.session_state.setdefault("theme", "light")
    st.session_state.setdefault("page", "Home")
    st.session_state.setdefault("dark_toggle", st.session_state["theme"] == "dark")


def goto(page):
    st.session_state["page"] = page


def sync_theme():
    st.session_state["theme"] = "dark" if st.session_state.get("dark_toggle") else "light"


def header():
    st.markdown(ui.header_html(""), unsafe_allow_html=True)
    nav_col, theme_col = st.columns([5, 1])
    with nav_col:
        selected = st.segmented_control(
            "Navigation", PAGES, key="page", label_visibility="collapsed",
            default=st.session_state.get("page", "Home"),
        )
        if selected:
            st.session_state["page"] = selected
    with theme_col:
        st.toggle("Dark mode", key="dark_toggle", on_change=sync_theme)


def footer():
    # Keep the page clean; the project identity is carried by the header.
    return


# --------------------------------------------------------------------------
# Pages
# --------------------------------------------------------------------------
def page_home():
    try:
        data = get_historical()
    except Exception as exc:  # show a helpful message instead of a stack trace
        st.error(f"Historical data could not be loaded: {exc}")
        return
    stops = data["stops"]
    st.markdown(ui.card(
        "What RailPulse does",
        "<p>RailPulse looks at how late each train ran at every station, and predicts the delay at the "
        "<b>upcoming</b> stations from the train's last recorded position.</p>"
        "<p><span class='rp-tag sched'>Scheduled</span> timetable &nbsp;"
        "<span class='rp-tag actual'>Actual</span> recorded running &nbsp;"
        "<span class='rp-tag pred'>Predicted</span> model estimate.</p>",
    ), unsafe_allow_html=True)
    c = st.columns(4)
    dates = pd.to_datetime(stops["start_date"])
    values = [
        ("Trains", f"{stops['train_number'].nunique():,}"),
        ("Journeys", f"{stops[['train_number', 'start_date']].drop_duplicates().shape[0]:,}"),
        ("Stations", f"{stops['station_code'].nunique():,}"),
        ("Dates covered", f"{dates.min():%d %b} - {dates.max():%d %b %Y}"),
    ]
    for col, (label, value) in zip(c, values):
        col.markdown(ui.metric(label, value), unsafe_allow_html=True)
    st.caption("Historical journey data · Select a train to explore its route, recorded delays and station-wise estimates.")
    st.button("Check your train", key="home_go", on_click=goto, args=("Check Your Train",))


def _select_train(catalog, key_prefix):
    query = st.text_input("Search by train number or name", key=f"{key_prefix}_q", placeholder="e.g. 12951 or RAJDHANI")
    found = train_service.search_catalog(catalog, query)
    if found.empty:
        st.warning("No train matches this search.")
        return None
    shown = found.head(500)
    if len(found) > len(shown):
        st.caption(f"Showing the first {len(shown)} of {len(found)} matches - refine the search to narrow it.")
    label = st.selectbox("Train", shown["label"].tolist(), key=f"{key_prefix}_train")
    return shown.loc[shown["label"] == label, "train_number"].iloc[0]


def page_check():
    try:
        data = get_historical()
    except Exception as exc:
        st.error(f"Historical data could not be loaded: {exc}")
        return

    stops, catalog = data["stops"], data["catalog"]
    train = _select_train(catalog, "hist")
    if train is None:
        return
    dates = train_service.journey_dates(stops, train)
    if not dates:
        st.info("No journey dates are available for this train.")
        return
    start = st.selectbox(
        "Journey date", dates,
        format_func=lambda d: pd.Timestamp(d).strftime("%d %b %Y"),
        key="date_historical",
    )
    journey = train_service.get_journey(stops, train, start)
    selection = ("Historical replay", str(train), str(start))
    if st.session_state.get("selection") != selection:
        st.session_state["selection"] = selection
        st.session_state.pop("analysis", None)
        st.session_state.pop("prediction", None)

    st.markdown(
        f"**{ui.esc(train_service.journey_title(journey))}** · "
        f"{len(journey)} station records · {pd.Timestamp(start):%d %b %Y}"
    )
    b1, b2 = st.columns(2)
    with b1:
        if ui.button("Analyse Train", key="btn_analyse"):
            st.session_state["analysis"] = selection
            st.session_state.pop("prediction", None)
    with b2:
        if ui.button("Predict Delay", key="btn_predict_open"):
            st.session_state["prediction"] = selection
            st.session_state.pop("analysis", None)

    if st.session_state.get("analysis") == selection:
        show_analysis(data, stops, train, journey)
    elif st.session_state.get("prediction") == selection:
        show_prediction(data, journey, False)


def show_analysis(data, stops, train, journey):
    theme = st.session_state["theme"]
    route = route_service.build_route_table(journey)
    summary = route_service.route_summary(route)

    st.subheader("Route Analysis")
    c = st.columns(4)
    c[0].markdown(ui.metric("Stations", summary["stations"]), unsafe_allow_html=True)
    c[1].markdown(ui.metric("Delay recorded at", f"{summary['recorded_stations']}"), unsafe_allow_html=True)
    c[2].markdown(ui.metric("Max delay", "n/a" if summary["max_delay_min"] is None else f"{summary['max_delay_min']:.0f} min"), unsafe_allow_html=True)
    c[3].markdown(ui.metric("Average delay", "n/a" if summary["mean_delay_min"] is None else f"{summary['mean_delay_min']:.0f} min"), unsafe_allow_html=True)
    if summary["unrecorded_stations"]:
        st.markdown(ui.note(f"{summary['unrecorded_stations']} station(s) have no recorded actual time; they appear as gaps and are not estimated."), unsafe_allow_html=True)
    if route["observed_delay"].notna().any():
        ui.plot(ui.route_delay_chart(route, theme), key="route_chart")
    else:
        st.markdown(ui.note("No actual running information was recorded for this journey.", warn=True), unsafe_allow_html=True)
    with st.expander("Station-by-station timeline (scheduled vs actual)", expanded=False):
        st.markdown(ui.timeline_html(route), unsafe_allow_html=True)

    st.subheader("Historical Analysis")
    st.markdown(ui.note(ha.coverage_text(data["stops"])), unsafe_allow_html=True)
    years = ha.available_years(data["stops"])
    year = st.selectbox("Year", years, index=len(years) - 1, key="hist_year") if years else None
    history = ha.train_station_history(data["stops"], train, year)
    if history["observed_delay"].notna().any():
        order = ha.station_order(history)
        ui.plot(ui.history_chart(history, order, theme, year), key="hist_chart")
        ui.table(ha.station_summary(history).round(1))
    else:
        st.info("No historical delay records for this train in the selected year.")


def show_prediction(data, journey, operational=False):
    theme = st.session_state["theme"]
    try:
        bundle = get_bundle()
    except (FileNotFoundError, ValueError) as exc:
        st.error(f"The prediction model could not be loaded: {exc}")
        return

    # Only offer stations where the observed delay and the next scheduled arrival
    # are both available. This prevents selecting a station from which no model
    # prediction can legally be made.
    from src.utils.features import build_pair_frame
    try:
        pairs = build_pair_frame(journey)
    except (ValueError, KeyError) as exc:
        st.warning(f"This journey does not contain the required station information: {exc}")
        return
    ready = pairs[pairs["valid_for_prediction"]].copy()
    if ready.empty:
        st.info(
            "A prediction is not available for this journey because no station has both "
            "a recorded running delay and a valid scheduled arrival at the next station."
        )
        return

    positions = ready["_pos"].astype(int).tolist()
    names = dict(zip(ready["_pos"].astype(int), ready["station_name"].fillna(ready["station_code"])))
    as_of = st.selectbox(
        "Predict from the last recorded station",
        positions,
        index=len(positions) - 1,
        format_func=lambda p: f"{names.get(p, p)} · stop {p}",
        key="asof",
    )
    result = ps.predict_journey(
        journey, bundle, as_of_pos=int(as_of),
        source="historical_replay", weather_source="archive_observed",
        station_profile=data["profile"], history_days=data["history_days"],
        include_hindsight=True,
    )
    if result.status != "ok":
        st.info(result.reason)
        return

    a = result.as_of
    st.markdown(ui.card(
        "Prediction starting point",
        f"<p><span class='rp-tag actual'>Recorded</span> {ui.esc(a['station_name'])} · "
        f"current delay <b>{ui.esc(ui.fmt_delay(a['delay_min']))}</b></p>"
        f"<p>Predictions begin from this recorded delay. Later stations are chained estimates.</p>",
    ), unsafe_allow_html=True)

    u = result.upcoming
    # Display flags prominently as compact, readable cards, not buried in a table.
    st.subheader("Station alerts")
    flagged = u[u["has_alert"]]
    if flagged.empty:
        st.caption("No alert conditions were identified for the predicted stations.")
    else:
        for _, row in flagged.iterrows():
            alert_lines = []
            for alert in row["alerts"]:
                if alert["kind"] != "info":
                    alert_lines.append(
                        f"{ui.alert_tag(alert['kind'])} {ui.esc(alert['text'])}"
                    )
            if alert_lines:
                st.markdown(
                    ui.card(ui.esc(row["station_name"]), "<div>" + "<br>".join(alert_lines) + "</div>"),
                    unsafe_allow_html=True,
                )
    st.caption("Alerts distinguish recorded conditions, possible contributing factors and model expectations. They do not confirm a cause.")

    ui.plot(ui.prediction_graph2(result, theme, True), key="prediction_delay_graph")
    table = pd.DataFrame({
        "Station": u["station_name"],
        "Scheduled arrival": u["scheduled_arrival"].map(ui.fmt_time),
        "Predicted arrival": u["predicted_arrival"].map(ui.fmt_time),
        "Estimated delay": u["predicted_delay_min"].round(0).astype("Int64").astype(str) + " min",
        "Alert": u["has_alert"].map({True: "⚑ Alert", False: "—"}),
    })
    if "recorded_actual_delay_min" in u.columns:
        table["Recorded delay (replay)"] = u["recorded_actual_delay_min"].map(
            lambda x: "—" if pd.isna(x) else f"{x:.0f} min"
        )
    ui.table(table)
    st.caption("The first estimate uses a recorded delay. Each later estimate builds on the previous prediction and may be less reliable.")


def page_reports():
    try:
        data = get_historical()
    except Exception as exc:
        st.error(f"Reports could not be loaded: {exc}")
        return

    stops = data["stops"]
    st.subheader("Railway delay overview")
    st.caption("A simple view of recorded delays in the available journey data.")

    # Average observed arrival delay by train category.
    valid = stops[
        stops["route_pos"].notna()
        & ~stops["is_origin"].astype(bool)
        & stops["arrival_delay_min"].notna()
    ].copy()
    if valid.empty:
        st.info("There are not enough recorded arrival delays to build these reports.")
        return

    import plotly.graph_objects as go
    p = styles.palette(st.session_state["theme"])
    c = styles.chart_colors(st.session_state["theme"])

    if "category" in valid.columns:
        category = (
            valid.groupby("category", dropna=False)["arrival_delay_min"]
            .mean().sort_values(ascending=False).reset_index()
        )
        category["category"] = category["category"].fillna("Unknown").astype(str)
        fig = go.Figure(go.Bar(
            x=category["category"], y=category["arrival_delay_min"],
            marker_color=c["predicted"], hovertemplate="%{x}<br>Average delay: %{y:.1f} min<extra></extra>",
        ))
        fig.update_layout(
            title="Average recorded arrival delay by train category",
            xaxis_title="Train category", yaxis_title="Average delay (minutes)",
            height=360, paper_bgcolor=p["surface"], plot_bgcolor=p["surface"],
            font=dict(color=p["text"]), margin=dict(l=35, r=20, t=60, b=45),
        )
        ui.plot(fig, key="report_category")

    station = (
        valid.groupby(["station_code", "station_name"], dropna=False)["arrival_delay_min"]
        .agg(["mean", "count"]).reset_index()
    )
    station = station[station["count"] >= 5].sort_values("mean", ascending=False).head(12)
    if not station.empty:
        station["label"] = station["station_name"].fillna(station["station_code"]).astype(str)
        fig = go.Figure(go.Bar(
            x=station["mean"], y=station["label"], orientation="h",
            marker_color=c["actual"],
            customdata=station["count"],
            hovertemplate="%{y}<br>Average delay: %{x:.1f} min<br>Recorded arrivals: %{customdata}<extra></extra>",
        ))
        fig.update_layout(
            title="Stations with the highest average recorded arrival delay",
            xaxis_title="Average delay (minutes)", yaxis_title="Station",
            height=440, paper_bgcolor=p["surface"], plot_bgcolor=p["surface"],
            font=dict(color=p["text"]), margin=dict(l=35, r=20, t=60, b=45),
        )
        fig.update_yaxes(autorange="reversed", gridcolor=c["grid"])
        fig.update_xaxes(gridcolor=c["grid"])
        ui.plot(fig, key="report_stations")

    st.caption(
        f"Based on {len(valid):,} recorded station arrivals across "
        f"{pd.to_datetime(stops['start_date']).dt.normalize().nunique()} journey dates."
    )


def main():
    init_state()
    st.markdown(styles.build_css(st.session_state["theme"]), unsafe_allow_html=True)
    header()
    page = st.session_state.get("page", "Home")
    if page not in PAGES:
        page = "Home"
        st.session_state["page"] = page
    {"Home": page_home, "Check Your Train": page_check, "Reports": page_reports}[page]()
    footer()


main()
