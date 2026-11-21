"""Reusable UI pieces: version-robust Streamlit wrappers, HTML blocks and Plotly charts."""
from __future__ import annotations

import html

import numpy as np
import pandas as pd

from app import styles

try:  # Streamlit/Plotly are imported lazily so the module can be unit-tested without them
    import streamlit as st
except Exception:  # pragma: no cover
    st = None
try:
    import plotly.graph_objects as go
except Exception:  # pragma: no cover
    go = None


# --------------------------------------------------------------------------
# Streamlit wrappers (newer Streamlit uses width="stretch", older use_container_width)
# --------------------------------------------------------------------------
def _stretch_call(func, *args, **kwargs):
    try:
        return func(*args, width="stretch", **kwargs)
    except TypeError:
        return func(*args, use_container_width=True, **kwargs)


def plot(fig, key=None):
    return _stretch_call(st.plotly_chart, fig, key=key)


def table(df, key=None, hide_index=True):
    """Theme-aware compact table; HTML avoids Streamlit's fixed canvas text colours."""
    if df is None or df.empty:
        st.info("No records to display.")
        return
    shown = df.reset_index(drop=True) if hide_index else df
    html_table = shown.to_html(index=not hide_index, escape=True, border=0, classes="rp-data-table")
    st.markdown(html_table, unsafe_allow_html=True)


def button(label, key):
    return _stretch_call(st.button, label, key=key)


def download(label, data, file_name, mime, key):
    return _stretch_call(st.download_button, label, data=data, file_name=file_name, mime=mime, key=key)


# --------------------------------------------------------------------------
# HTML blocks
# --------------------------------------------------------------------------
def esc(value) -> str:
    return html.escape("" if value is None else str(value))


def header_html(last_data_note: str = "") -> str:
    return (
        '<div class="rp-banner"><div class="rp-logo">RP</div><div>'
        '<div class="rp-title">RailPulse</div>'
        '<div class="rp-sub">Railway Intelligence and Predictive Delay Analysis</div></div></div>'
    )


def card(title: str, body_html: str) -> str:
    return f'<div class="rp-card"><h4>{esc(title)}</h4>{body_html}</div>'


def metric(label: str, value) -> str:
    return f'<div class="rp-metric"><div class="l">{esc(label)}</div><div class="v">{esc(value)}</div></div>'


def note(text: str, warn: bool = False) -> str:
    return f'<div class="{"rp-warn" if warn else "rp-note"}">{esc(text)}</div>'


def fmt_time(ts) -> str:
    if ts is None or pd.isna(ts):
        return "-"
    return pd.Timestamp(ts).strftime("%d %b %H:%M")


def fmt_delay(value) -> str:
    if value is None or pd.isna(value):
        return "not recorded"
    value = float(value)
    return f"{value:+.0f} min" if value else "on time"


def timeline_html(route: pd.DataFrame) -> str:
    """Route as a vertical timeline: scheduled vs actual and recorded delay per stop."""
    parts = ['<div class="rp-timeline">']
    for _, r in route.iterrows():
        delay = r["observed_delay"]
        cls = "none" if pd.isna(delay) else ("late" if delay >= 15 else "")
        sched = r["scheduled_departure"] if r["is_origin"] else r["scheduled_arrival"]
        act = r["actual_departure"] if r["is_origin"] else r["actual_arrival"]
        parts.append(
            f'<div class="rp-stop {cls}"><div class="n">{esc(r["display_name"])} '
            f'<span class="rp-tag info">{esc(r["role"])}</span></div>'
            f'<div class="d"><span class="rp-tag sched">Scheduled</span>{fmt_time(sched)} &nbsp; '
            f'<span class="rp-tag actual">Actual</span>{fmt_time(act)} &nbsp; Delay: {fmt_delay(delay)}</div></div>'
        )
    parts.append("</div>")
    return "".join(parts)


def alert_tag(kind: str) -> str:
    labels = {"observed": "Observed condition", "possible": "Possible factor", "model": "Model expectation", "info": "Note"}
    return f'<span class="rp-tag {esc(kind)}">{labels.get(kind, kind)}</span>'


# --------------------------------------------------------------------------
# Charts
# --------------------------------------------------------------------------
def _naive(series):
    s = pd.to_datetime(series)
    if getattr(s.dt, "tz", None) is not None:
        s = s.dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    return s


def _layout(fig, theme, title, ytitle, xtitle="Station"):
    c = styles.chart_colors(theme)
    p = styles.palette(theme)
    fig.update_layout(
        title=title, height=430, margin=dict(l=40, r=20, t=60, b=90),
        paper_bgcolor=p["surface"], plot_bgcolor=p["surface"], font=dict(color=p["text"]),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        xaxis=dict(title=xtitle, gridcolor=c["grid"], tickangle=-45),
        yaxis=dict(title=ytitle, gridcolor=c["grid"]),
        hovermode="x unified",
        hoverlabel=dict(
            bgcolor=p["surface"], bordercolor=p["border"],
            font=dict(color=p["text"], size=12),
        ),
    )
    return fig


def route_delay_chart(route: pd.DataFrame, theme: str):
    """Route Analysis: ONE line - recorded delay at each station along the route."""
    c = styles.chart_colors(theme)
    r = route[route["role"] != "Unscheduled stop"]
    fig = go.Figure(go.Scatter(
        x=r["stop_label"], y=r["observed_delay"], mode="lines+markers", name="Recorded delay (actual)",
        line=dict(color=c["actual"], width=2), connectgaps=False, customdata=r["station_name"],
        hovertemplate="%{customdata}<br>Delay: %{y:.0f} min<extra></extra>",
    ))
    fig.add_hline(y=0, line_dash="dot", line_color=c["scheduled"])
    return _layout(fig, theme, "Recorded delay along the route (gaps = delay not recorded)", "Delay (minutes)")


def history_chart(history: pd.DataFrame, order: list, theme: str, year=None):
    """Historical Analysis: one line per recorded journey date, station-wise."""
    fig = go.Figure()
    palette = ["#12285a", "#a63d40", "#2e7d5b", "#b7791f", "#6a4c93", "#1d7fa6"]
    if theme == "dark":
        palette = ["#8fb0ff", "#ff9a9d", "#5ec19a", "#e0b04f", "#c3a6ff", "#6fd0f0"]
    for i, (date, g) in enumerate(history.groupby("start_date")):
        g = g.set_index("stop_label").reindex(order)
        fig.add_trace(go.Scatter(
            x=order, y=g["observed_delay"], mode="lines+markers", name=str(date), connectgaps=False,
            line=dict(color=palette[i % len(palette)], width=2),
        ))
    suffix = f" - {year}" if year else ""
    return _layout(fig, theme, f"Recorded delay by journey date{suffix}", "Delay (minutes)")


def prediction_graph1(result, theme: str, show_recorded: bool):
    """Graph 1: scheduled vs predicted arrival times (+ last known actual)."""
    c = styles.chart_colors(theme)
    u = result.upcoming
    a = result.as_of
    x = [a["station_code"]] + u["station_code"].tolist()
    sched = pd.concat([pd.Series([a["scheduled_time"]]), u["scheduled_arrival"]], ignore_index=True)
    sched = _naive(sched)
    pred = _naive(u["predicted_arrival"])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=sched, mode="lines+markers", name="Scheduled", line=dict(color=c["scheduled"], dash="dash")))
    fig.add_trace(go.Scatter(
        x=[a["station_code"]], y=_naive(pd.Series([a["actual_time"]])), mode="markers", name="Last recorded actual",
        marker=dict(color=c["actual"], size=13, symbol="diamond"),
    ))
    fig.add_trace(go.Scatter(
        x=u["station_code"], y=pred, mode="lines+markers", name="Predicted arrival", line=dict(color=c["predicted"], width=2),
        customdata=u["station_name"], hovertemplate="%{customdata}<br>Predicted: %{y|%d %b %H:%M}<extra></extra>",
    ))
    flagged = u[u["has_alert"]]
    if len(flagged):
        fig.add_trace(go.Scatter(
            x=flagged["station_code"], y=_naive(flagged["predicted_arrival"]), mode="markers", name="Alert flag",
            marker=dict(color=c["alert"], size=14, symbol="triangle-up", line=dict(width=1, color="#000")),
        ))
    if show_recorded and "recorded_actual_arrival" in u.columns:
        rec = u.dropna(subset=["recorded_actual_arrival"])
        if len(rec):
            fig.add_trace(go.Scatter(
                x=rec["station_code"], y=_naive(rec["recorded_actual_arrival"]), mode="lines+markers",
                name="Recorded actual (replay only)", line=dict(color=c["actual"], dash="dot"),
            ))
    return _layout(fig, theme, "Graph 1 - Scheduled vs predicted arrival time", "Time of day")


def prediction_graph2(result, theme: str, show_recorded: bool):
    """Graph 2: predicted delay progression, starting from the last recorded delay."""
    c = styles.chart_colors(theme)
    u = result.upcoming
    a = result.as_of
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=[a["station_code"]], y=[a["delay_min"]], mode="markers", name="Last recorded delay (actual)",
        marker=dict(color=c["actual"], size=13, symbol="diamond"),
    ))
    fig.add_trace(go.Scatter(
        x=[a["station_code"]] + u["station_code"].tolist(), y=[a["delay_min"]] + u["predicted_delay_min"].tolist(),
        mode="lines+markers", name="Predicted delay", line=dict(color=c["predicted"], width=2),
    ))
    flagged = u[u["has_alert"]]
    if len(flagged):
        fig.add_trace(go.Scatter(
            x=flagged["station_code"], y=flagged["predicted_delay_min"], mode="markers", name="Alert flag",
            marker=dict(color=c["alert"], size=14, symbol="triangle-up", line=dict(width=1, color="#000")),
        ))
    if show_recorded and "recorded_actual_delay_min" in u.columns:
        rec = u.dropna(subset=["recorded_actual_delay_min"])
        if len(rec):
            fig.add_trace(go.Scatter(
                x=rec["station_code"], y=rec["recorded_actual_delay_min"], mode="lines+markers",
                name="Recorded actual (replay only)", line=dict(color=c["actual"], dash="dot"),
            ))
    fig.add_hline(y=0, line_dash="dot", line_color=c["scheduled"])
    return _layout(fig, theme, "Graph 2 - Predicted delay progression", "Delay (minutes)")
