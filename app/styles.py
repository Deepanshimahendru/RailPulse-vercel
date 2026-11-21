"""Theme and CSS for the RailPulse dashboard (navy / white / muted red, dark + light, responsive)."""
from __future__ import annotations

LIGHT = {
    "bg": "#f4f6fa", "surface": "#ffffff", "text": "#14213d", "muted": "#5b6577",
    "primary": "#12285a", "primary_text": "#ffffff", "accent": "#a63d40", "border": "#d5dbe6",
    "ok": "#2e7d5b", "warn": "#b7791f", "info_bg": "#eaf0fb", "alert_bg": "#fbeeee",
}
DARK = {
    "bg": "#0c1428", "surface": "#142040", "text": "#e8edf7", "muted": "#9fb0cf",
    "primary": "#2c4a8f", "primary_text": "#ffffff", "accent": "#d9777a", "border": "#2a3b66",
    "ok": "#5ec19a", "warn": "#e0b04f", "info_bg": "#1a2a52", "alert_bg": "#3a1f2a",
}
# colours used by charts (kept distinguishable in both themes)
CHART = {
    "light": {"scheduled": "#5b6577", "actual": "#12285a", "predicted": "#a63d40", "grid": "#e3e8f0", "alert": "#b7791f"},
    "dark": {"scheduled": "#9fb0cf", "actual": "#8fb0ff", "predicted": "#ff9a9d", "grid": "#2a3b66", "alert": "#e0b04f"},
}


def palette(theme: str) -> dict:
    return DARK if theme == "dark" else LIGHT


def chart_colors(theme: str) -> dict:
    return CHART["dark" if theme == "dark" else "light"]


def build_css(theme: str) -> str:
    p = palette(theme)
    return f"""
<style>
:root {{
  --rp-bg:{p['bg']}; --rp-surface:{p['surface']}; --rp-text:{p['text']}; --rp-muted:{p['muted']};
  --rp-primary:{p['primary']}; --rp-accent:{p['accent']}; --rp-border:{p['border']};
  --rp-ok:{p['ok']}; --rp-warn:{p['warn']}; --rp-info:{p['info_bg']}; --rp-alert:{p['alert_bg']};
}}
.stApp {{ background: var(--rp-bg); color: var(--rp-text); }}
.stApp p, .stApp label, .stApp li, .stApp h1, .stApp h2, .stApp h3, .stApp h4 {{ color: var(--rp-text); }}
header[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 1rem; max-width: 1200px; }}
.rp-banner {{ background: var(--rp-surface); border:1px solid var(--rp-border); border-top:4px solid var(--rp-accent);
  padding: 1rem 1.25rem; display:flex; align-items:center; gap:1rem; flex-wrap:wrap; margin-bottom:.75rem; }}
.rp-logo {{ width:52px; height:52px; border-radius:50%; background: var(--rp-primary); color:#fff; display:flex;
  align-items:center; justify-content:center; font-weight:700; font-size:1.2rem; }}
.rp-title {{ font-size:1.6rem; font-weight:700; color: var(--rp-primary); line-height:1.1; }}
.rp-sub {{ color: var(--rp-muted); font-size:.9rem; }}
.rp-card {{ background: var(--rp-surface); border:1px solid var(--rp-border); border-left:4px solid var(--rp-primary);
  padding:.9rem 1.1rem; border-radius:4px; margin-bottom:.75rem; }}
.rp-card h4 {{ margin:0 0 .35rem 0; color: var(--rp-primary); }}
.rp-metric {{ background: var(--rp-surface); border:1px solid var(--rp-border); padding:.7rem .9rem; border-radius:4px; }}
.rp-metric .v {{ font-size:1.5rem; font-weight:700; color: var(--rp-primary); }}
.rp-metric .l {{ font-size:.78rem; color: var(--rp-muted); text-transform:uppercase; letter-spacing:.04em; }}
.rp-note {{ background: var(--rp-info); border-left:4px solid var(--rp-primary); padding:.6rem .9rem; border-radius:4px; margin:.5rem 0; font-size:.92rem; }}
.rp-warn {{ background: var(--rp-alert); border-left:4px solid var(--rp-accent); padding:.6rem .9rem; border-radius:4px; margin:.5rem 0; font-size:.92rem; }}
.rp-tag {{ display:inline-block; padding:.05rem .5rem; border-radius:10px; font-size:.72rem; font-weight:600; margin-right:.3rem; }}
.rp-tag.sched {{ background:#e6e9f0; color:#3a4560; }}
.rp-tag.actual {{ background:#dbe6ff; color:#12285a; }}
.rp-tag.pred {{ background:#f6dcdc; color:#8a2f32; }}
.rp-tag.observed {{ background:#dbe6ff; color:#12285a; }}
.rp-tag.possible {{ background:#fbefd5; color:#7a5412; }}
.rp-tag.model {{ background:#f6dcdc; color:#8a2f32; }}
.rp-tag.info {{ background:#e6e9f0; color:#3a4560; }}
.rp-timeline {{ border-left:3px solid var(--rp-border); margin-left:.6rem; padding-left:1rem; }}
.rp-stop {{ position:relative; padding:.25rem 0 .55rem 0; }}
.rp-stop:before {{ content:''; position:absolute; left:-1.55rem; top:.55rem; width:12px; height:12px; border-radius:50%;
  background: var(--rp-primary); border:2px solid var(--rp-surface); }}
.rp-stop.late:before {{ background: var(--rp-accent); }}
.rp-stop.none:before {{ background: var(--rp-muted); }}
.rp-stop .n {{ font-weight:600; }}
.rp-stop .d {{ font-size:.82rem; color: var(--rp-muted); }}
.rp-footer {{ color: var(--rp-muted); font-size:.78rem; text-align:center; padding:1rem 0 .5rem 0; border-top:1px solid var(--rp-border); margin-top:1.5rem; }}
div[data-testid="stButton"] > button, div[data-testid="stDownloadButton"] > button {{
  background: var(--rp-primary) !important; color: #fff !important;
  border: 1px solid var(--rp-primary) !important; border-radius: 6px; font-weight: 600;
  min-height: 2.5rem; opacity: 1 !important;
}}
div[data-testid="stButton"] > button:hover, div[data-testid="stDownloadButton"] > button:hover {{
  background: var(--rp-accent) !important; border-color: var(--rp-accent) !important; color: #fff !important;
}}
div[data-testid="stButton"] button *, div[data-testid="stDownloadButton"] button * {{
  color: #fff !important; opacity: 1 !important;
}}
div[data-testid="stSegmentedControl"] button {{
  color: var(--rp-text) !important; border-color: var(--rp-border) !important;
}}
div[data-testid="stSegmentedControl"] button[aria-pressed="true"] {{
  background: var(--rp-primary) !important; color: #fff !important;
}}
div[data-testid="stSegmentedControl"] button[aria-pressed="true"] * {{ color: #fff !important; }}
.stTextInput input, .stSelectbox [data-baseweb="select"] > div,
.stDateInput input, .stNumberInput input {{
  background: var(--rp-surface) !important; color: var(--rp-text) !important;
  border-color: var(--rp-border) !important;
}}
div[data-testid="stDataFrame"], div[data-testid="stTable"] {{
  color: var(--rp-text) !important;
}}
div[data-testid="stDataFrame"] [role="grid"] {{
  background: var(--rp-surface) !important; color: var(--rp-text) !important;
}}
div[data-testid="stAlert"] {{ color: var(--rp-text) !important; }}
.rp-data-table {{ width:100%; border-collapse:collapse; background:var(--rp-surface); color:var(--rp-text); font-size:.9rem; }}
.rp-data-table th {{ background:var(--rp-primary); color:#fff !important; text-align:left; padding:.65rem .75rem; }}
.rp-data-table td {{ color:var(--rp-text) !important; border-bottom:1px solid var(--rp-border); padding:.6rem .75rem; }}
.rp-data-table tr:hover td {{ background:var(--rp-info); }}
.stCaption, [data-testid="stCaptionContainer"] {{ color: var(--rp-muted) !important; }}
.rp-title {{ color: var(--rp-text) !important; }}
.rp-card h4, .rp-metric .v {{ color: var(--rp-text) !important; }}
@media (max-width: 700px) {{
  .rp-title {{ font-size:1.2rem; }} .block-container {{ padding-left:.6rem; padding-right:.6rem; }}
  .rp-metric .v {{ font-size:1.15rem; }}
}}
</style>
"""
