"""JSTT Scanner — Streamlit Multi-Asset JSTT Scanner v7.0.

Combines Camarilla Filter / Q-Trend Filter's Definedge & Upstox auth, live LTP
(WebSocket + REST), daily NSE.json auto-updater, and NSE Bhavcopy fetchers/uploaders
with the full JSTT Scanner v7.0 (JSTT-SM.txt) Pine Script v6 logic for Spot,
Indices, and ATM Options.
"""

from __future__ import annotations

import base64
import os
import time
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st

from broker_api import (
    fetch_candles_batch,
    fetch_ltp,
    login_definedge_step1,
    login_definedge_step2,
)
from jstt import (
    DEFAULT_HTF_LEN_BASE,
    DEFAULT_HTF_MANUAL_TF,
    DEFAULT_HTF_USE_DYNAMIC,
    DEFAULT_MA_RSI_PERIOD,
    DEFAULT_MA_RSI_TYPE,
    DEFAULT_MA_TYPE,
    DEFAULT_RSI_PERIOD,
    HTF_TF_OPTIONS,
    MA_TYPE_OPTIONS,
    PERIOD_OPTIONS,
    SCAN_TF_OPTIONS,
    SORT_OPTIONS,
    STOCK_GROUPS,
    analyze_symbol_from_candles,
    analyze_symbol_from_ohlc,
    compute_htfsma_length,
    sort_scanner_df,
)
from nse_data import (
    FILES,
    NSE_JSON_PATH,
    download_nse_json,
    ensure_fresh_nse_json,
    extract_cm_ohlc_from_bhavcopy,
    fetch_nse_bhavcopy_range,
    fetch_single_nse_bhavcopy,
    get_ist_now,
    load_api_creds,
    load_ltp_cache,
    load_meta,
    load_nse_instruments,
    process_fo_bhavcopy,
    process_uploaded_files,
    resolve_index_instruments,
    resolve_stock_instruments,
    save_api_creds,
    save_ltp_cache,
    save_meta,
)

st.set_page_config(
    page_title="JSTT Scanner",
    page_icon="⚡",
    layout="wide",
)

# =====================================================================
# THEME SYSTEM (Mirrors Q-Trend Filter / Camarilla Filter Light & Dark)
# =====================================================================
THEMES = {
    "light": {
        "sidebar_bg": "#f0f2f6",
        "surface": "#ffffff",
        "surface_alt": "#f1f5f9",
        "border": "#e2e8f0",
        "text": "#0f172a",
        "muted": "#64748b",
        "topbar_grad": "linear-gradient(135deg, #ffffff 0%, #f1f5f9 100%)",
        "pill_bg": "#ffffff",
        "pill_text": "#334155",
        "live_bg": "#ecfdf5",
        "live_border": "#a7f3d0",
        "live_text": "#065f46",
        "cached_bg": "#fffbeb",
        "cached_border": "#fde68a",
        "cached_text": "#92400e",
        "mode_bg": "#eff6ff",
        "mode_border": "#bfdbfe",
        "mode_text": "#1e40af",
        "dte_bg": "#dbeafe",
        "dte_text": "#1d4ed8",
        "green_bg": "rgba(16, 185, 129, 0.22)",
        "red_bg": "rgba(239, 68, 68, 0.22)",
        "gray_bg": "rgba(148, 163, 184, 0.20)",
        "yellow_bg": "rgba(250, 204, 21, 0.45)",
        "purple_bg": "rgba(168, 85, 247, 0.30)",
        "kpi_green": "#059669",
        "kpi_red": "#dc2626",
        "kpi_blue": "#0284c7",
        "kpi_purple": "#7e22ce",
    },
    "dark": {
        "sidebar_bg": "#262730",
        "surface": "#111827",
        "surface_alt": "#1e293b",
        "border": "#1f2937",
        "text": "#f1f5f9",
        "muted": "#94a3b8",
        "topbar_grad": "linear-gradient(135deg, #111827 0%, #0f172a 100%)",
        "pill_bg": "#1e293b",
        "pill_text": "#e2e8f0",
        "live_bg": "#064e3b",
        "live_border": "#065f46",
        "live_text": "#6ee7b7",
        "cached_bg": "#451a03",
        "cached_border": "#92400e",
        "cached_text": "#fcd34d",
        "mode_bg": "#172554",
        "mode_border": "#1e40af",
        "mode_text": "#93c5fd",
        "dte_bg": "#1e3a8a",
        "dte_text": "#bfdbfe",
        "green_bg": "rgba(16, 185, 129, 0.30)",
        "red_bg": "rgba(239, 68, 68, 0.30)",
        "gray_bg": "rgba(148, 163, 184, 0.22)",
        "yellow_bg": "rgba(250, 204, 21, 0.38)",
        "purple_bg": "rgba(168, 85, 247, 0.36)",
        "kpi_green": "#34d399",
        "kpi_red": "#f87171",
        "kpi_blue": "#38bdf8",
        "kpi_purple": "#c084fc",
    },
}


def get_active_theme_mode() -> str:
    try:
        st_theme = getattr(getattr(st.context, "theme", None), "type", None)
    except Exception:
        st_theme = None
    return st_theme if st_theme in ("light", "dark") else "light"


@st.cache_data(show_spinner=False)
def _load_logo_b64() -> str:
    logo_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "jstt_logo.png")
    if not os.path.exists(logo_path):
        return ""
    try:
        with open(logo_path, "rb") as f:
            return base64.b64encode(f.read()).decode("ascii")
    except Exception:
        return ""


def inject_theme_css(theme_mode: str) -> None:
    t = THEMES.get(theme_mode, THEMES["light"])
    st.markdown(f"""
<style>
    hr {{ margin-top: 0.45em !important; margin-bottom: 0.45em !important; }}
    .block-container {{
        padding-top: 2.1rem !important;
        padding-bottom: 1.0rem !important;
        max-width: 100% !important;
    }}
    header[data-testid="stHeader"] {{
        background-color: transparent !important;
        z-index: 99 !important;
    }}
    div[data-testid="stButton"] > button,
    div[data-testid="stDownloadButton"] > button {{
        border-radius: 8px !important;
        font-weight: 600 !important;
    }}
    div[data-testid="stDataFrame"] {{
        font-weight: 600 !important;
        border-radius: 10px;
    }}

    /* Docked Right Filter Sidebar */
    .st-key-right_filter_sidebar {{
        position: fixed !important;
        top: 0 !important;
        right: 0 !important;
        width: 325px !important;
        height: 100vh !important;
        overflow-y: auto !important;
        z-index: 998 !important;
        background-color: {t['sidebar_bg']} !important;
        border-left: 1px solid {t['border']} !important;
        padding: 3.3rem 1rem 1.5rem 1rem !important;
        box-shadow: -4px 0 18px rgba(15, 23, 42, 0.08) !important;
        transition: transform 0.2s ease, opacity 0.2s ease !important;
    }}
    body:has(#js-filter-toggle-cb:checked) .st-key-right_filter_sidebar {{
        transform: translateX(100%) !important;
        opacity: 0 !important;
        pointer-events: none !important;
    }}
    @media (min-width: 992px) {{
        body:not(:has(#js-filter-toggle-cb:checked)):has(.st-key-right_filter_sidebar) .block-container {{
            padding-right: 345px !important;
        }}
        body:has(#js-filter-toggle-cb:checked):has(.st-key-right_filter_sidebar) .block-container {{
            padding-right: 3.5rem !important;
        }}
    }}
    .js-sidebar-arrow-btn {{
        background: transparent;
        border: none;
        border-radius: 0.5rem;
        padding: 0.25rem;
        width: 2.25rem;
        height: 2.25rem;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        color: {t['muted']};
        cursor: pointer;
    }}
    .js-sidebar-arrow-btn:hover {{
        background: rgba(151, 166, 195, 0.18);
        color: {t['text']};
    }}
    .js-material-icon {{
        font-family: "Material Symbols Rounded";
        font-weight: 400;
        font-size: 1.5rem;
        line-height: 1;
        user-select: none;
    }}
    .js-filter-expand-btn {{
        position: fixed !important;
        top: 3.35rem !important;
        right: 0.75rem !important;
        z-index: 998 !important;
    }}
    body:not(:has(#js-filter-toggle-cb:checked)) .js-filter-expand-btn {{ display: none !important; }}
    body:has(#js-filter-toggle-cb:checked) .js-filter-expand-btn {{ display: inline-flex !important; }}

    /* Top Header Card */
    .js-topbar {{
        background: {t['topbar_grad']};
        border: 1px solid {t['border']};
        border-radius: 14px;
        padding: 12px 18px;
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 12px;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.08);
        margin-bottom: 0.75rem;
    }}
    .js-brand {{
        display: flex;
        align-items: center;
        gap: 14px;
    }}
    .js-logo-img {{
        height: 44px;
        width: auto;
        border-radius: 8px;
        object-fit: cover;
        border: 1px solid {t['border']};
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.15);
    }}
    .js-title {{
        margin: 0;
        color: {t['text']};
        font-size: 1.46rem;
        font-weight: 700;
        line-height: 1.2;
        letter-spacing: -0.02em;
    }}
    .js-subtitle {{
        color: {t['muted']};
        font-size: 0.8rem;
        font-weight: 500;
        margin-top: 2px;
    }}
    .js-badges {{
        display: flex;
        align-items: center;
        flex-wrap: wrap;
        gap: 8px;
        margin-left: auto;
    }}
    .js-pill {{
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 5px 12px;
        border-radius: 999px;
        font-size: 0.81rem;
        font-weight: 600;
        border: 1px solid {t['border']};
        background: {t['pill_bg']};
        color: {t['pill_text']};
        white-space: nowrap;
    }}
    .js-pill-live {{ background: {t['live_bg']}; border-color: {t['live_border']}; color: {t['live_text']}; }}
    .js-pill-cached {{ background: {t['cached_bg']}; border-color: {t['cached_border']}; color: {t['cached_text']}; }}
    .js-pill-mode {{ background: {t['mode_bg']}; border-color: {t['mode_border']}; color: {t['mode_text']}; }}
    .js-dte-chip {{
        background: {t['dte_bg']};
        color: {t['dte_text']};
        padding: 1px 7px;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 700;
    }}
    .js-meta-row {{
        display: flex;
        align-items: center;
        flex-wrap: wrap;
        gap: 8px;
        color: {t['muted']};
        font-size: 0.85rem;
        margin: 0.15rem 0 0.35rem 0;
    }}
    .js-dot {{ width: 8px; height: 8px; border-radius: 50%; display: inline-block; }}
    .js-dot-live {{ background: #10b981; animation: jsPulse 2s infinite; }}
    .js-dot-cached {{ background: #f59e0b; }}
    @keyframes jsPulse {{
        0% {{ box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.7); }}
        70% {{ box-shadow: 0 0 0 6px rgba(16, 185, 129, 0); }}
        100% {{ box-shadow: 0 0 0 0 rgba(16, 185, 129, 0); }}
    }}

    /* Chips & KPI Strip */
    .js-active-bar {{
        display: flex;
        align-items: center;
        flex-wrap: wrap;
        gap: 6px;
        margin-bottom: 0.45rem;
    }}
    .js-chip {{
        display: inline-flex;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 600;
        background: {t['surface_alt']};
        border: 1px solid {t['border']};
        color: {t['pill_text']};
    }}
    .js-kpi-grid {{
        display: grid;
        grid-template-columns: repeat(5, minmax(0, 1fr));
        gap: 10px;
        margin: 0.3rem 0 0.75rem 0;
    }}
    @media (max-width: 1180px) {{
        .js-kpi-grid {{
            grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
        }}
    }}
    .js-kpi-card {{
        background: {t['surface']};
        border: 1px solid {t['border']};
        border-radius: 10px;
        padding: 10px 14px;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.05);
    }}
    .js-kpi-label {{
        font-size: 0.70rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: {t['muted']};
        margin-bottom: 3px;
    }}
    .js-kpi-value {{
        font-size: 1.22rem;
        font-weight: 700;
        color: {t['text']};
        line-height: 1.25;
    }}
    .js-kpi-sub {{ font-size: 0.75rem; color: {t['muted']}; margin-top: 2px; font-weight: 500; }}

    /* Aligned Section Header Cards + CSV Button Row */
    .st-key-hdr_row_js_fo_ce,
    .st-key-hdr_row_js_fo_pe,
    .st-key-hdr_row_js_stocks,
    .st-key-hdr_row_js_indices {{
        display: flex !important;
        flex-direction: row !important;
        flex-wrap: nowrap !important;
        align-items: center !important;
        gap: 8px !important;
        width: 100% !important;
        margin: 0.15rem 0 -0.4rem 0 !important;
    }}
    .st-key-hdr_row_js_fo_ce > [data-testid="stElementContainer"],
    .st-key-hdr_row_js_fo_pe > [data-testid="stElementContainer"],
    .st-key-hdr_row_js_stocks > [data-testid="stElementContainer"],
    .st-key-hdr_row_js_indices > [data-testid="stElementContainer"] {{
        margin: 0 !important;
        padding: 0 !important;
        display: flex !important;
        align-items: center !important;
    }}
    .st-key-hdr_row_js_fo_ce > [data-testid="stElementContainer"]:first-child,
    .st-key-hdr_row_js_fo_pe > [data-testid="stElementContainer"]:first-child,
    .st-key-hdr_row_js_stocks > [data-testid="stElementContainer"]:first-child,
    .st-key-hdr_row_js_indices > [data-testid="stElementContainer"]:first-child {{
        flex: 1 1 0% !important;
        width: auto !important;
        min-width: 0 !important;
    }}
    .st-key-hdr_row_js_fo_ce > [data-testid="stElementContainer"]:last-child,
    .st-key-hdr_row_js_fo_pe > [data-testid="stElementContainer"]:last-child,
    .st-key-hdr_row_js_stocks > [data-testid="stElementContainer"]:last-child,
    .st-key-hdr_row_js_indices > [data-testid="stElementContainer"]:last-child {{
        flex: 0 0 auto !important;
        width: auto !important;
    }}
    .st-key-hdr_row_js_fo_ce [data-testid="stMarkdown"],
    .st-key-hdr_row_js_fo_pe [data-testid="stMarkdown"],
    .st-key-hdr_row_js_stocks [data-testid="stMarkdown"],
    .st-key-hdr_row_js_indices [data-testid="stMarkdown"],
    .st-key-hdr_row_js_fo_ce [data-testid="stMarkdownContainer"],
    .st-key-hdr_row_js_fo_pe [data-testid="stMarkdownContainer"],
    .st-key-hdr_row_js_stocks [data-testid="stMarkdownContainer"],
    .st-key-hdr_row_js_indices [data-testid="stMarkdownContainer"] {{
        margin: 0 !important;
        padding: 0 !important;
        width: 100% !important;
        display: flex !important;
        align-items: center !important;
    }}
    .st-key-hdr_row_js_fo_ce div[data-testid="stDownloadButton"],
    .st-key-hdr_row_js_fo_pe div[data-testid="stDownloadButton"],
    .st-key-hdr_row_js_stocks div[data-testid="stDownloadButton"],
    .st-key-hdr_row_js_indices div[data-testid="stDownloadButton"] {{
        margin: 0 !important;
        padding: 0 !important;
        display: flex !important;
        align-items: center !important;
        flex: 0 0 auto !important;
    }}
    .st-key-hdr_row_js_fo_ce div[data-testid="stDownloadButton"] > button,
    .st-key-hdr_row_js_fo_pe div[data-testid="stDownloadButton"] > button,
    .st-key-hdr_row_js_stocks div[data-testid="stDownloadButton"] > button,
    .st-key-hdr_row_js_indices div[data-testid="stDownloadButton"] > button {{
        height: 44px !important;
        min-height: 44px !important;
        padding: 0 14px !important;
        margin: 0 !important;
        white-space: nowrap !important;
        border-radius: 10px !important;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.05) !important;
    }}
    .js-section-hdr {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 16px;
        width: 100%;
        height: 44px;
        min-height: 44px;
        box-sizing: border-box;
        padding: 0 14px;
        border-radius: 10px;
        border: 1px solid {t['border']};
        background: {t['surface']};
        margin: 0;
        font-weight: 700;
        font-size: 0.98rem;
        color: {t['text']};
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.06);
    }}
    .js-section-hdr-ce {{
        border-left: 4px solid {t['kpi_green']};
        background: linear-gradient(90deg, {t['live_bg']} 0%, {t['surface']} 55%);
    }}
    .js-section-hdr-pe {{
        border-left: 4px solid {t['kpi_red']};
        background: linear-gradient(90deg, {t['red_bg']} 0%, {t['surface']} 55%);
    }}
    .js-section-hdr-spot {{
        border-left: 4px solid {t['kpi_blue']};
        background: linear-gradient(90deg, {t['mode_bg']} 0%, {t['surface']} 55%);
    }}
    .js-count-pill {{
        background: {t['surface_alt']};
        border: 1px solid {t['border']};
        color: {t['pill_text']};
        padding: 2px 10px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
        white-space: nowrap;
    }}
    .js-count-pill-ce {{
        background: {t['live_bg']};
        border-color: {t['live_border']};
        color: {t['live_text']};
    }}
    .js-count-pill-pe {{
        background: {t['red_bg']};
        border-color: {t['kpi_red']};
        color: {t['kpi_red']};
    }}
    .js-count-pill-spot {{
        background: {t['mode_bg']};
        border-color: {t['mode_border']};
        color: {t['mode_text']};
    }}
</style>
""", unsafe_allow_html=True)


THEME_MODE = get_active_theme_mode()
THEME = THEMES[THEME_MODE]
inject_theme_css(THEME_MODE)


def render_header(
    provider: Optional[str] = None,
    is_live: bool = False,
    data_mode: str = "",
    htf_info: str = "",
    target_exp=None,
) -> None:
    now_str = get_ist_now().strftime("%H:%M:%S")
    feed_pill = ""
    if provider:
        if is_live:
            feed_pill = (
                f'<span class="js-pill js-pill-live">'
                f'<span class="js-dot js-dot-live"></span>Live: {provider}</span>'
            )
        else:
            feed_pill = (
                f'<span class="js-pill js-pill-cached">'
                f'<span class="js-dot js-dot-cached"></span>{provider}: EOD / Offline</span>'
            )
    mode_pill = f'<span class="js-pill js-pill-mode">{data_mode}</span>' if data_mode else ""
    htf_pill = f'<span class="js-pill">HTFSMA: {htf_info}</span>' if htf_info else ""
    exp_pill = ""
    if target_exp is not None:
        exp_date = pd.to_datetime(target_exp).date()
        days_left = max(0, (exp_date - get_ist_now().date()).days)
        exp_str = target_exp.strftime("%d-%b-%Y") if hasattr(target_exp, "strftime") else str(target_exp)
        exp_pill = (
            f'<span class="js-pill js-pill-mode" style="gap:8px;">'
            f'<span class="js-dte-chip">{days_left} DTE</span>'
            f'📅 {exp_str}</span>'
        )
    time_pill = f'<span class="js-pill">🕒 {now_str} IST</span>'

    logo_b64 = _load_logo_b64()
    logo_html = (
        f'<img class="js-logo-img" src="data:image/png;base64,{logo_b64}" alt="JSTT" />'
        if logo_b64
        else ""
    )

    badges_html = "".join(p for p in (mode_pill, htf_pill, feed_pill, exp_pill, time_pill) if p)
    st.markdown(
        f'<div class="js-topbar">'
        f'<div class="js-brand">{logo_html}'
        f'<div>'
        f'<div class="js-title">JSTT Scanner</div>'
        f'<div class="js-subtitle">Multi-Asset JSTT Scanner v7.0 · Strength Meter / JSTT Cloud / HTF CR / BO · Options · Spot &amp; Indices</div>'
        f'</div></div>'
        f'<div class="js-badges">{badges_html}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


# =====================================================================
# DEFAULT JSTT SCANNER SETTINGS (Matches JSTT-SM.txt v7.0)
# =====================================================================
CLOUD_FILTER_OPTIONS = ["All", "Up", "Down", "Zone", "► Inside", "Green Cloud", "Red Cloud"]

DEFAULT_FILTERS: Dict[str, Any] = {
    "search": "",
    "scan_tf": "15",
    "use_stock_group": False,
    "group_sel": "High Alpha 1",
    "sort_by": "Percentage",
    "bo_period": "PD",
    "c_size_pct_val": 0.33,
    "back_days": 0,
    "htf_back_days": 0,
    # Filter Settings
    "cloud_filter": "All",
    "hl_meter": False,
    "meter_lower": 60.0,
    "meter_upper": 70.0,
    "show_time_hl": False,
    "time_hl_lower": 1430,
    "time_hl_upper": 1530,
    "filter_extremes": False,
    "filter_extremes1": 80,
    "filter_extremes2": 20,
    "filter_ltp_on": True,
    "filter_ltp_val": 1500.0,
    # Design / Columns
    "show_stock_tb": True,
    "show_idx_tb": False,
    "show_ltp": True,
    "show_percent": True,
    "show_meter": True,
    "show_jstt": True,
    "show_sm": True,
    "show_crossover": True,
    "show_bo": True,
    "color_all_rows": True,
    # Advanced Engine Parameters (Pine constants)
    "rsi_period": DEFAULT_RSI_PERIOD,
    "ma_type": DEFAULT_MA_TYPE,
    "ma_rsi_period": DEFAULT_MA_RSI_PERIOD,
    "ma_rsi_type": DEFAULT_MA_RSI_TYPE,
    "htf_len_base": DEFAULT_HTF_LEN_BASE,
    "htf_use_dynamic": DEFAULT_HTF_USE_DYNAMIC,
    "htf_manual_tf": DEFAULT_HTF_MANUAL_TF,
    # Options-only
    "layout": "↔️ Split",
    "min_strike": "1000",
    "max_lot": "300",
    "chk_tv": True,
    "chk_tp": False,
    "chk_broker": False,
}


def render_filter_sidebar(show_options_controls: bool = False) -> Dict[str, Any]:
    """Docked right sidebar containing all JSTT Scanner v7.0 filters & columns."""
    if "js_filters" not in st.session_state:
        st.session_state["js_filters"] = dict(DEFAULT_FILTERS)
    sf = st.session_state["js_filters"]

    with st.container(key="right_filter_sidebar"):
        dh_arrow, dh_title, dh_reset = st.columns([0.55, 2.15, 0.75], vertical_alignment="center")
        with dh_arrow:
            st.html(
                '<label for="js-filter-toggle-cb" class="js-sidebar-arrow-btn" '
                'title="Collapse Filters sidebar"><span class="js-material-icon">'
                'keyboard_double_arrow_right</span></label>'
            )
        dh_title.markdown('<div style="font-size:1.1rem;font-weight:700;white-space:nowrap;">🎛️ JSTT Filters</div>', unsafe_allow_html=True)
        if dh_reset.button("↺", key="js_reset_filters_btn", help="Reset filters", width="stretch"):
            st.session_state["js_filters"] = dict(DEFAULT_FILTERS)
            for k in list(st.session_state.keys()):
                if k.startswith("jsw_"):
                    st.session_state.pop(k, None)
            st.rerun()

        st.markdown("---")
        search = st.text_input(
            "🔍 Search",
            value=sf["search"],
            placeholder="Symbol...",
            key="jsw_search",
        )

        if show_options_controls:
            layout_opts = ["↔️ Split", "📈 CE Max", "📉 PE Max"]
            layout_view = st.radio(
                "Layout",
                options=layout_opts,
                index=layout_opts.index(sf["layout"]) if sf.get("layout") in layout_opts else 0,
                key="jsw_layout",
            )
            st.caption("Options Filters")
            om1, om2 = st.columns(2)
            min_strike = om1.text_input("Min Strike", value=str(sf.get("min_strike", "1000")), key="jsw_min_strike")
            max_lot = om2.text_input("📦 Max Lot", value=str(sf.get("max_lot", "300")), key="jsw_max_lot")
        else:
            layout_view = sf.get("layout", "↔️ Split")
            min_strike = str(sf.get("min_strike", "1000"))
            max_lot = str(sf.get("max_lot", "300"))

        st.caption("Scan Settings")

        def _on_toggle_stock_group() -> None:
            if st.session_state.get("jsw_use_group"):
                st.session_state["_fo_scope_choice"] = "Selected Group"
                st.session_state["_spot_scope_choice"] = "Selected Group"
                st.session_state["fo_scope_radio_grp"] = "Selected Group"
                st.session_state["spot_scope_radio_grp"] = "Selected Group"

        use_stock_group = st.checkbox(
            "Stock Group",
            value=bool(sf.get("use_stock_group", False)),
            help="Turn ON to enable the Stock Group selector and automatically switch to 'Selected Group' scope alongside All F&O / All Spot.",
            on_change=_on_toggle_stock_group,
            key="jsw_use_group",
        )
        if use_stock_group:
            g_list = list(STOCK_GROUPS.keys()) + ["All Groups"]
            group_sel = st.selectbox(
                "Select Group",
                options=g_list,
                index=g_list.index(sf["group_sel"]) if sf["group_sel"] in g_list else 0,
                help="Sector/alpha stock basket used when 'Selected Group' scope is active.",
                key="jsw_group",
            )
        else:
            group_sel = sf.get("group_sel", "High Alpha 1")
        c1, c2 = st.columns(2)
        scan_tf = c1.selectbox(
            "Scan TF",
            options=SCAN_TF_OPTIONS,
            index=SCAN_TF_OPTIONS.index(sf["scan_tf"]) if sf["scan_tf"] in SCAN_TF_OPTIONS else 1,
            key="jsw_tf",
        )
        sort_by = c2.selectbox(
            "Sort By",
            options=SORT_OPTIONS,
            index=SORT_OPTIONS.index(sf["sort_by"]) if sf["sort_by"] in SORT_OPTIONS else 0,
            key="jsw_sort",
        )
        b1, b2 = st.columns(2)
        bo_period = b1.selectbox(
            "BO High/Low",
            options=PERIOD_OPTIONS,
            index=PERIOD_OPTIONS.index(sf["bo_period"]) if sf["bo_period"] in PERIOD_OPTIONS else 0,
            key="jsw_bo_p",
        )
        c_size_pct_val = b2.number_input(
            "Candle Size (%)",
            min_value=0.0, max_value=20.0, value=float(sf["c_size_pct_val"]),
            step=0.01, format="%.2f",
            help="Minimum candle body (%) to trigger BO column breakout.",
            key="jsw_bo_sz",
        )
        bd1, bd2 = st.columns(2)
        back_days = bd1.number_input(
            "SM Back Days",
            min_value=0, max_value=9, value=int(sf["back_days"]),
            step=1,
            help="Previous trading days for SM column (0 = Today).",
            key="jsw_sm_bd",
        )
        htf_back_days = bd2.number_input(
            "CR Back Days",
            min_value=0, max_value=9, value=int(sf["htf_back_days"]),
            step=1,
            help="Previous trading days for CR column (0 = Today).",
            key="jsw_cr_bd",
        )

        st.markdown("---")
        st.caption("Filter Settings")
        cloud_filter = st.selectbox(
            "JSTT Cloud Filter",
            options=CLOUD_FILTER_OPTIONS,
            index=CLOUD_FILTER_OPTIONS.index(sf.get("cloud_filter", "All"))
            if sf.get("cloud_filter", "All") in CLOUD_FILTER_OPTIONS
            else 0,
            help="Filter table rows by JSTT Cloud position (Up, Down, Zone, Inside) or Cloud color (Green / Red).",
            key="jsw_cloud_flt",
        )
        if not show_options_controls:
            lt1, lt2 = st.columns([1.0, 1.1], vertical_alignment="center")
            filter_ltp_on = lt1.checkbox("LTP Abv", value=bool(sf["filter_ltp_on"]), key="jsw_flt_ltp")
            filter_ltp_val = lt2.number_input(
                "Min LTP", value=float(sf["filter_ltp_val"]), step=50.0,
                label_visibility="collapsed", key="jsw_ltp_val",
            )
        else:
            filter_ltp_on = bool(sf["filter_ltp_on"])
            filter_ltp_val = float(sf["filter_ltp_val"])

        hl_meter = st.checkbox(
            "Meter Line Highlight (Purple b/w)",
            value=bool(sf["hl_meter"]),
            help="Highlight Meter Line cell in purple when value is between Lower and Upper.",
            key="jsw_hl_meter",
        )
        m1, m2 = st.columns(2)
        meter_lower = m1.number_input("Meter Min", value=float(sf["meter_lower"]), step=1.0, key="jsw_m_low")
        meter_upper = m2.number_input("Meter Max", value=float(sf["meter_upper"]), step=1.0, key="jsw_m_high")

        show_time_hl = st.checkbox(
            "SM Time Range (HHMM)",
            value=bool(sf["show_time_hl"]),
            help="Hard filter: only show symbols with SM crossover between these times.",
            key="jsw_time_hl",
        )
        tm1, tm2 = st.columns(2)
        time_hl_lower = tm1.number_input("Start", min_value=0, max_value=2359, value=int(sf["time_hl_lower"]), step=5, key="jsw_t_low")
        time_hl_upper = tm2.number_input("End", min_value=0, max_value=2359, value=int(sf["time_hl_upper"]), step=5, key="jsw_t_high")

        filter_extremes = st.checkbox(
            "SM Crossover Extremes",
            value=bool(sf["filter_extremes"]),
            help="Hard filter: only keep Strength Meter crossovers above Abv or below Blw.",
            key="jsw_flt_ext",
        )
        ex1, ex2 = st.columns(2)
        filter_extremes1 = ex1.number_input("Abv", min_value=0, max_value=100, value=int(sf["filter_extremes1"]), step=1, key="jsw_ext1")
        filter_extremes2 = ex2.number_input("Blw", min_value=0, max_value=100, value=int(sf["filter_extremes2"]), step=1, key="jsw_ext2")

        st.markdown("---")
        st.caption("Table Display")
        if not show_options_controls:
            d1, d2 = st.columns(2)
            show_stock_tb = d1.checkbox("Stocks Table", value=bool(sf["show_stock_tb"]), key="jsw_tb_stock")
            show_idx_tb = d2.checkbox("Indices Table", value=bool(sf["show_idx_tb"]), key="jsw_tb_idx")
        else:
            show_stock_tb = bool(sf["show_stock_tb"])
            show_idx_tb = bool(sf["show_idx_tb"])

        c_a, c_b = st.columns(2)
        show_ltp = c_a.checkbox("Show LTP", value=bool(sf["show_ltp"]), key="jsw_ltp")
        show_percent = c_b.checkbox("Show % CHG", value=bool(sf["show_percent"]), key="jsw_pct")
        c_c, c_d = st.columns(2)
        show_meter = c_c.checkbox("Show Meter", value=bool(sf["show_meter"]), key="jsw_mtr")
        show_jstt = c_d.checkbox("Show JSTT", value=bool(sf["show_jstt"]), key="jsw_jstt")
        c_e, c_f = st.columns(2)
        show_sm = c_e.checkbox("Show SM", value=bool(sf["show_sm"]), key="jsw_sm")
        show_crossover = c_f.checkbox("Show CR", value=bool(sf["show_crossover"]), key="jsw_cr")
        c_g, c_h = st.columns(2)
        show_bo = c_g.checkbox("Show BO", value=bool(sf["show_bo"]), key="jsw_bo")
        color_all_rows = c_h.checkbox(
            "SM Rows Filled",
            value=bool(sf["color_all_rows"]),
            help="ON = Color all rows in SM column by Strength vs Meter; OFF = Only color rows with a visible timestamp.",
            key="jsw_fill",
        )

        if show_options_controls:
            st.caption("F&O Scrip Columns")
            sc1, sc2, sc3 = st.columns(3)
            chk_tv = sc1.checkbox("TV", value=bool(sf["chk_tv"]), key="jsw_tv")
            chk_tp = sc2.checkbox("TP", value=bool(sf["chk_tp"]), key="jsw_tp")
            chk_broker = sc3.checkbox("Broker", value=bool(sf["chk_broker"]), key="jsw_broker")
        else:
            chk_tv = bool(sf["chk_tv"])
            chk_tp = bool(sf["chk_tp"])
            chk_broker = bool(sf["chk_broker"])

        with st.expander("Engine Settings (Pine Constants)", expanded=False):
            ep1, ep2 = st.columns(2)
            rsi_period = ep1.number_input("RSI Period", min_value=2, max_value=100, value=int(sf["rsi_period"]), key="jsw_rsi_p")
            ma_type = ep2.selectbox("Price MA", options=MA_TYPE_OPTIONS, index=MA_TYPE_OPTIONS.index(sf["ma_type"]), key="jsw_ma_t")
            mp1, mp2 = st.columns(2)
            ma_rsi_period = mp1.number_input("Meter MA Len", min_value=2, max_value=100, value=int(sf["ma_rsi_period"]), key="jsw_mrsi_p")
            ma_rsi_type = mp2.selectbox("Meter MA", options=MA_TYPE_OPTIONS, index=MA_TYPE_OPTIONS.index(sf["ma_rsi_type"]), key="jsw_mrsi_t")
            ht1, ht2 = st.columns(2)
            htf_len_base = ht1.number_input("HTF Base Len", min_value=1, max_value=200, value=int(sf["htf_len_base"]), key="jsw_htf_len")
            htf_use_dynamic = ht2.checkbox("Dynamic HTF", value=bool(sf["htf_use_dynamic"]), key="jsw_htf_dyn")
            htf_manual_tf = st.selectbox(
                "Manual HTF",
                options=HTF_TF_OPTIONS,
                index=HTF_TF_OPTIONS.index(sf["htf_manual_tf"]) if sf["htf_manual_tf"] in HTF_TF_OPTIONS else 2,
                disabled=htf_use_dynamic,
                key="jsw_htf_man",
            )

        st.session_state["js_filters"] = {
            "search": search,
            "scan_tf": scan_tf,
            "use_stock_group": use_stock_group,
            "group_sel": group_sel,
            "sort_by": sort_by,
            "bo_period": bo_period,
            "c_size_pct_val": float(c_size_pct_val),
            "back_days": int(back_days),
            "htf_back_days": int(htf_back_days),
            "cloud_filter": cloud_filter,
            "hl_meter": hl_meter,
            "meter_lower": float(meter_lower),
            "meter_upper": float(meter_upper),
            "show_time_hl": show_time_hl,
            "time_hl_lower": int(time_hl_lower),
            "time_hl_upper": int(time_hl_upper),
            "filter_extremes": filter_extremes,
            "filter_extremes1": int(filter_extremes1),
            "filter_extremes2": int(filter_extremes2),
            "filter_ltp_on": filter_ltp_on,
            "filter_ltp_val": float(filter_ltp_val),
            "show_stock_tb": show_stock_tb,
            "show_idx_tb": show_idx_tb,
            "show_ltp": show_ltp,
            "show_percent": show_percent,
            "show_meter": show_meter,
            "show_jstt": show_jstt,
            "show_sm": show_sm,
            "show_crossover": show_crossover,
            "show_bo": show_bo,
            "color_all_rows": color_all_rows,
            "rsi_period": int(rsi_period),
            "ma_type": ma_type,
            "ma_rsi_period": int(ma_rsi_period),
            "ma_rsi_type": ma_rsi_type,
            "htf_len_base": int(htf_len_base),
            "htf_use_dynamic": bool(htf_use_dynamic),
            "htf_manual_tf": htf_manual_tf,
            "layout": layout_view,
            "min_strike": min_strike,
            "max_lot": max_lot,
            "chk_tv": chk_tv,
            "chk_tp": chk_tp,
            "chk_broker": chk_broker,
        }

    st.html(
        '<input type="checkbox" id="js-filter-toggle-cb" '
        'style="position:fixed;opacity:0;pointer-events:none;width:0;height:0;" />'
        '<label for="js-filter-toggle-cb" class="js-sidebar-arrow-btn js-filter-expand-btn" '
        'title="Open Filters sidebar"><span class="js-material-icon">'
        'keyboard_double_arrow_left</span></label>'
    )
    return st.session_state["js_filters"]


# =====================================================================
# TABLE STYLING & KPIs
# =====================================================================
def _sm_header_label(sf: Dict[str, Any]) -> str:
    hdr = "EXTREME-SM" if sf["filter_extremes"] else "SM"
    if int(sf["back_days"]) > 0:
        hdr += f" ({int(sf['back_days'])})"
    return hdr


def _cr_header_label(sf: Dict[str, Any]) -> str:
    hdr = "CR"
    if int(sf["htf_back_days"]) > 0:
        hdr += f" ({int(sf['htf_back_days'])})"
    return hdr


def _build_display_frame(df_raw: pd.DataFrame, sf: Dict[str, Any], include_fo_cols: bool = False):
    if df_raw.empty:
        return pd.DataFrame(), pd.DataFrame(), {}

    df = df_raw[df_raw["HasData"] == True].copy()  # noqa: E712
    if df.empty:
        return pd.DataFrame(), pd.DataFrame(), {}

    if sf["search"].strip():
        q = sf["search"].strip().lower()
        df = df[df["Symbol"].astype(str).str.lower().str.contains(q, regex=False)]
    if sf["filter_ltp_on"]:
        df = df[df["LTP"] >= float(sf["filter_ltp_val"])]
    cloud_flt = str(sf.get("cloud_filter", "All"))
    if cloud_flt == "Up":
        df = df[df["sig"] == 1]
    elif cloud_flt == "Down":
        df = df[df["sig"] == -1]
    elif cloud_flt == "Zone":
        df = df[df["sig"] == 2]
    elif cloud_flt == "► Inside":
        df = df[df["sig"] == 0]
    elif cloud_flt == "Green Cloud":
        df = df[df["cloud_dir"] == 1]
    elif cloud_flt == "Red Cloud":
        df = df[df["cloud_dir"] == -1]
    if sf["filter_extremes"]:
        df = df[df["sm_time_ms"] > 0]
    if sf["show_time_hl"]:
        t_low = int(sf["time_hl_lower"])
        t_high = int(sf["time_hl_upper"])
        tz_ist = get_ist_now().tzinfo

        def _in_range(ms: int) -> bool:
            if not ms or ms <= 0:
                return False
            dt = datetime.fromtimestamp(ms / 1000.0, tz=tz_ist)
            hhmm = dt.hour * 100 + dt.minute
            return t_low <= hhmm <= t_high

        df = df[df["sm_time_ms"].apply(_in_range)]

    if include_fo_cols:
        ms_raw = str(sf.get("min_strike", "")).strip()
        if ms_raw and "StrikePrice" in df.columns:
            try:
                df = df[df["StrikePrice"] >= float(ms_raw)]
            except ValueError:
                pass
        ml_raw = str(sf.get("max_lot", "")).strip()
        if ml_raw and "Lot Size" in df.columns:
            try:
                df = df[df["Lot Size"] <= float(ml_raw)]
            except ValueError:
                pass

    df = sort_scanner_df(df, sf["sort_by"])
    df.index = range(1, len(df) + 1)
    df.index.name = "Sr."

    sm_col = _sm_header_label(sf)
    cr_col = _cr_header_label(sf)
    bo_col = f"BO: {sf['bo_period']}"

    disp = pd.DataFrame(index=df.index)
    disp["Symbol"] = df["Symbol"]
    if include_fo_cols:
        for col in ("StrikePrice", "Lot Size"):
            if col in df.columns:
                disp[col] = df[col]
    if sf["show_ltp"]:
        disp["LTP"] = df["LTP"]
    if sf["show_percent"]:
        disp["% CHG"] = df["% CHG"]
    if sf["show_meter"]:
        disp["METER LINE"] = df["Meter"]
    if sf["show_jstt"]:
        disp["JSTT CLOUD"] = df["JSTT Cloud"]
    if sf["show_sm"]:
        disp[sm_col] = df["SM"]
    if sf["show_crossover"]:
        disp[cr_col] = df["CR"]
    if sf["show_bo"]:
        disp[bo_col] = df["BO"]

    if include_fo_cols:
        if sf["chk_tv"] and "Tradingview Scrip" in df.columns:
            disp["Tradingview Scrip"] = df["Tradingview Scrip"]
        if sf["chk_tp"] and "Trade Point Scrip" in df.columns:
            disp["Trade Point Scrip"] = df["Trade Point Scrip"]
        if sf["chk_broker"] and "Broker Scrip" in df.columns:
            disp["Broker Scrip"] = df["Broker Scrip"]

    col_map = {"sm_col": sm_col, "cr_col": cr_col, "bo_col": bo_col}
    return disp, df, col_map


def _render_styled_table(
    title: str, df_raw: pd.DataFrame, sf: Dict[str, Any], key_prefix: str, include_fo_cols: bool = False
) -> None:
    disp, meta_df, col_map = _build_display_frame(df_raw, sf, include_fo_cols=include_fo_cols)
    ts = get_ist_now().strftime("%Y-%m-%d_%H-%M-%S")
    fname = f"{key_prefix}_{ts}.csv"
    csv_bytes = disp.to_csv(index=True).encode("utf-8") if not disp.empty else b""

    if key_prefix == "js_fo_ce":
        hdr_cls, pill_cls = "js-section-hdr js-section-hdr-ce", "js-count-pill js-count-pill-ce"
    elif key_prefix == "js_fo_pe":
        hdr_cls, pill_cls = "js-section-hdr js-section-hdr-pe", "js-count-pill js-count-pill-pe"
    else:
        hdr_cls, pill_cls = "js-section-hdr js-section-hdr-spot", "js-count-pill js-count-pill-spot"

    with st.container(horizontal=True, vertical_alignment="center", gap="small", key=f"hdr_row_{key_prefix}"):
        st.markdown(
            f'<div class="{hdr_cls}"><span>{title}</span>'
            f'<span class="{pill_cls}">{len(disp)} rows</span></div>',
            unsafe_allow_html=True,
            width="stretch",
        )
        st.download_button(
            "📥 CSV",
            data=csv_bytes,
            file_name=fname,
            mime="text/csv",
            key=f"dl_{key_prefix}",
            disabled=disp.empty,
            help=f"Download as {fname}",
        )

    if disp.empty:
        st.info("No matching symbols for the current filters.")
        return

    def _style_fn(data: pd.DataFrame) -> pd.DataFrame:
        t = THEME
        bg_yellow = f"background-color: {t['yellow_bg']};"
        bg_green = f"background-color: {t['green_bg']};"
        bg_red = f"background-color: {t['red_bg']};"
        bg_gray = f"background-color: {t['gray_bg']};"
        bg_purple = f"background-color: {t['purple_bg']};"

        styles = pd.DataFrame("", index=data.index, columns=data.columns)
        fill_all = bool(sf["color_all_rows"])
        hl_meter = bool(sf["hl_meter"])
        m_low = float(sf["meter_lower"])
        m_high = float(sf["meter_upper"])

        sm_col = col_map["sm_col"]
        cr_col = col_map["cr_col"]
        bo_col = col_map["bo_col"]

        is_rec = meta_df["sm_recent"].to_numpy(dtype=bool)
        if "Symbol" in data.columns:
            styles["Symbol"] = np.where(is_rec, bg_yellow, "")

        if "% CHG" in data.columns:
            pct_vals = meta_df["% CHG"].to_numpy(dtype=float)
            styles["% CHG"] = np.where(
                is_rec, bg_yellow,
                np.where(pct_vals > 0, bg_green, np.where(pct_vals < 0, bg_red, "")),
            )

        if "METER LINE" in data.columns:
            mv = pd.to_numeric(meta_df["Meter"], errors="coerce").to_numpy(dtype=float)
            valid_mv = ~np.isnan(mv)
            in_band = valid_mv & hl_meter & (mv >= m_low) & (mv <= m_high)
            styles["METER LINE"] = np.where(
                in_band, bg_purple,
                np.where(valid_mv & is_rec, bg_yellow, ""),
            )

        if "JSTT CLOUD" in data.columns:
            c_dir = meta_df["cloud_dir"].to_numpy(dtype=int)
            styles["JSTT CLOUD"] = np.where(
                c_dir == 1, bg_green, np.where(c_dir == -1, bg_red, bg_gray)
            )

        if sm_col in data.columns:
            if fill_all:
                sm_state = meta_df["sm_state"].to_numpy(dtype=int)
                styles[sm_col] = np.where(
                    sm_state == 1, bg_green, np.where(sm_state == -1, bg_red, "")
                )
            else:
                sm_has = data[sm_col].astype(str).to_numpy() != ""
                sm_dir = meta_df["sm_dir"].to_numpy(dtype=int)
                styles[sm_col] = np.where(
                    sm_has & (sm_dir == 1), bg_green,
                    np.where(sm_has & (sm_dir == -1), bg_red, ""),
                )

        if cr_col in data.columns:
            cr_has = data[cr_col].astype(str).to_numpy() != ""
            cr_dir = meta_df["cr_dir"].to_numpy(dtype=int)
            styles[cr_col] = np.where(
                cr_has & (cr_dir == 1), bg_green,
                np.where(cr_has & (cr_dir == -1), bg_red, ""),
            )

        if bo_col in data.columns:
            bo_has = data[bo_col].astype(str).to_numpy() != ""
            bo_dir = meta_df["bo_dir"].to_numpy(dtype=int)
            styles[bo_col] = np.where(
                bo_has & (bo_dir == 1), bg_green,
                np.where(bo_has & (bo_dir == -1), bg_red, ""),
            )

        return styles

    fmt: Dict[str, str] = {"LTP": "{:.2f}", "% CHG": "{:+.2f}%", "METER LINE": "{:.2f}"}
    if "StrikePrice" in disp.columns:
        fmt["StrikePrice"] = "{:.2f}"
    if "Lot Size" in disp.columns:
        fmt["Lot Size"] = "{:d}"

    height = min(900, max(180, 38 + len(disp) * 35))
    st.dataframe(
        disp.style.set_properties(**{"font-weight": "600", "text-align": "center"})
        .apply(_style_fn, axis=None)
        .format(fmt, na_rep="N/A"),
        width="stretch",
        height=height,
    )


def _render_kpis(df_raw: pd.DataFrame, sf: Dict[str, Any], scope_label: Optional[str] = None) -> None:
    df = df_raw[df_raw["HasData"] == True].copy() if not df_raw.empty else pd.DataFrame()  # noqa: E712
    total = len(df)
    c_up = int((df["sig"] == 1).sum()) if total else 0
    c_dn = int((df["sig"] == -1).sum()) if total else 0
    c_zone = int((df["sig"] == 2).sum()) if total else 0
    sm_bull = int((df["sm_state"] == 1).sum()) if total else 0
    sm_bear = int((df["sm_state"] == -1).sum()) if total else 0
    bo_up = int((df["bo_dir"] == 1).sum()) if total else 0
    bo_dn = int((df["bo_dir"] == -1).sum()) if total else 0

    top_str, top_sub = "—", "No data"
    if total:
        top_row = df.loc[df["% CHG"].idxmax()]
        top_str = str(top_row["Symbol"])
        top_sub = f"{top_row['% CHG']:+.2f}%"

    chips = [
        f"Group: {scope_label or sf['group_sel']}",
        f"TF: {sf['scan_tf']}",
        f"BO: {sf['bo_period']} ({sf['c_size_pct_val']:.2f}%)",
        f"Sort: {sf['sort_by']}",
    ]
    if sf["filter_ltp_on"]:
        chips.append(f"LTP ≥ {sf['filter_ltp_val']:.0f}")
    if str(sf.get("cloud_filter", "All")) != "All":
        chips.append(f"Cloud: {sf['cloud_filter']}")
    if sf["hl_meter"]:
        chips.append(f"Meter {sf['meter_lower']:.0f}–{sf['meter_upper']:.0f}")
    if sf["filter_extremes"]:
        chips.append(f"Extreme SM ≥{sf['filter_extremes1']} / ≤{sf['filter_extremes2']}")
    if sf["show_time_hl"]:
        chips.append(f"SM {sf['time_hl_lower']}–{sf['time_hl_upper']}")
    if int(sf["back_days"]) > 0:
        chips.append(f"SM Back: {int(sf['back_days'])}d")
    if int(sf["htf_back_days"]) > 0:
        chips.append(f"CR Back: {int(sf['htf_back_days'])}d")

    st.markdown(
        '<div class="js-active-bar">' + "".join(f'<span class="js-chip">{c}</span>' for c in chips) + "</div>",
        unsafe_allow_html=True,
    )
    st.markdown(f"""
<div class="js-kpi-grid">
    <div class="js-kpi-card">
        <div class="js-kpi-label">Scanned Symbols</div>
        <div class="js-kpi-value">{total}</div>
        <div class="js-kpi-sub">with valid data</div>
    </div>
    <div class="js-kpi-card">
        <div class="js-kpi-label">JSTT Cloud (Up / Dn / Zone)</div>
        <div class="js-kpi-value"><span style="color:{THEME['kpi_green']};">{c_up}</span> / <span style="color:{THEME['kpi_red']};">{c_dn}</span> / <span style="color:{THEME['kpi_blue']};">{c_zone}</span></div>
        <div class="js-kpi-sub">Price vs Cloud &amp; HTFSMA</div>
    </div>
    <div class="js-kpi-card">
        <div class="js-kpi-label">SM Strength State</div>
        <div class="js-kpi-value"><span style="color:{THEME['kpi_green']};">{sm_bull}</span> / <span style="color:{THEME['kpi_red']};">{sm_bear}</span></div>
        <div class="js-kpi-sub">Strength &gt; / &lt; Meter</div>
    </div>
    <div class="js-kpi-card">
        <div class="js-kpi-label">BO Up / BO Down</div>
        <div class="js-kpi-value"><span style="color:{THEME['kpi_green']};">{bo_up}</span> / <span style="color:{THEME['kpi_red']};">{bo_dn}</span></div>
        <div class="js-kpi-sub">{sf['bo_period']} High/Low</div>
    </div>
    <div class="js-kpi-card">
        <div class="js-kpi-label">Top Mover</div>
        <div class="js-kpi-value" style="font-size:1.1rem;">{top_str}</div>
        <div class="js-kpi-sub" style="color:{THEME['kpi_green']};font-weight:700;">{top_sub}</div>
    </div>
</div>
""", unsafe_allow_html=True)


# =====================================================================
# SCAN RUNNERS
# =====================================================================
def _get_group_symbols(group_sel: str) -> List[str]:
    if group_sel == "All Groups":
        seen = set()
        out = []
        for syms in STOCK_GROUPS.values():
            for s in syms:
                if s not in seen:
                    out.append(s)
                    seen.add(s)
        return out
    return STOCK_GROUPS.get(group_sel, [])


def _get_all_fo_stock_symbols(fo_df: pd.DataFrame) -> List[str]:
    if fo_df.empty or "underlying_symbol" not in fo_df.columns:
        return []
    syms = fo_df["underlying_symbol"].dropna().astype(str).str.upper().str.strip().unique().tolist()
    return sorted(syms)


def _analyze_kwargs(sf: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "scan_tf": sf["scan_tf"],
        "bo_period": sf["bo_period"],
        "bo_candle_size": float(sf["c_size_pct_val"]),
        "back_days": int(sf["back_days"]),
        "htf_back_days": int(sf["htf_back_days"]),
        "filter_extremes": bool(sf["filter_extremes"]),
        "filter_extremes1": int(sf["filter_extremes1"]),
        "filter_extremes2": int(sf["filter_extremes2"]),
        "rsi_period": int(sf["rsi_period"]),
        "ma_type": str(sf["ma_type"]),
        "ma_rsi_period": int(sf["ma_rsi_period"]),
        "ma_rsi_type": str(sf["ma_rsi_type"]),
        "htf_len_base": int(sf["htf_len_base"]),
        "htf_use_dynamic": bool(sf["htf_use_dynamic"]),
        "htf_manual_tf": str(sf["htf_manual_tf"]),
    }


def _file_sig(path: Optional[str]) -> Tuple[int, int]:
    if not path or not os.path.exists(path):
        return (0, 0)
    try:
        st_info = os.stat(path)
        return (int(st_info.st_mtime_ns), int(st_info.st_size))
    except OSError:
        return (0, 0)


@st.cache_data(show_spinner=False)
def _cached_cm_ohlc(cm_path: str, file_sig: Tuple[int, int], bo_mode: str) -> Dict[str, Dict[str, float]]:
    if file_sig == (0, 0):
        return {}
    return extract_cm_ohlc_from_bhavcopy(cm_path, bo_mode=bo_mode)


@st.cache_data(show_spinner=False)
def _cached_fo_bhavcopy(
    bhav_path: str,
    bhav_sig: Tuple[int, int],
    strike_path: Optional[str],
    strike_sig: Tuple[int, int],
    nse_sig: Tuple[int, int],
    target_expiry_index: int,
    bo_mode: str,
    _fo_json_df: pd.DataFrame,
):
    if bhav_sig == (0, 0):
        return pd.DataFrame(), None, []
    return process_fo_bhavcopy(
        bhav_path,
        _fo_json_df,
        target_expiry_index=target_expiry_index,
        strike_bhav_file=strike_path if strike_sig != (0, 0) else None,
        prev_bhav_file=None,
        bo_mode=bo_mode,
    )


def _engine_params_sig(sf: Dict[str, Any]) -> Tuple[Any, ...]:
    return (
        sf["scan_tf"],
        sf["bo_period"],
        float(sf["c_size_pct_val"]),
        int(sf["back_days"]),
        int(sf["htf_back_days"]),
        bool(sf["filter_extremes"]),
        int(sf["filter_extremes1"]),
        int(sf["filter_extremes2"]),
        int(sf["rsi_period"]),
        str(sf["ma_type"]),
        int(sf["ma_rsi_period"]),
        str(sf["ma_rsi_type"]),
        int(sf["htf_len_base"]),
        bool(sf["htf_use_dynamic"]),
        str(sf["htf_manual_tf"]),
    )


def _fetch_candles_with_progress(
    target_insts: List[Dict[str, str]],
    access_token: str,
    api_provider: str,
    scan_tf: str,
    bo_period: str,
    max_bd: int,
    label: str,
    max_workers: int = 8,
) -> Dict[str, pd.DataFrame]:
    if not target_insts or not access_token:
        return {}
    total = len(target_insts)
    prog_bar = st.progress(0.0, text=f"Fetching OHLCV candles for {label}: 0/{total}")

    def _on_progress(done: int, tot: int) -> None:
        prog_bar.progress(done / float(tot), text=f"Fetching OHLCV candles for {label}: {done}/{tot}")

    try:
        return fetch_candles_batch(
            target_insts,
            access_token,
            provider=api_provider,
            scan_tf=scan_tf,
            bo_mode=bo_period,
            max_back_days=max_bd,
            max_workers=max_workers,
            progress_callback=_on_progress,
        )
    finally:
        prog_bar.empty()


def run_equity_index_scan(
    instruments: List[Dict[str, str]],
    sf: Dict[str, Any],
    api_provider: str,
    access_token: str,
    ws_creds: Optional[Dict[str, str]],
    use_candles: bool,
    cm_ohlc_map: Dict[str, Dict[str, float]],
    fetch_live: bool,
    cache_label: str,
    auto_fetch_candles: bool = True,
) -> pd.DataFrame:
    if not instruments:
        return pd.DataFrame()

    key_field = "upstox_key" if api_provider == "Upstox" else "definedge_key"
    all_keys = [i[key_field] for i in instruments]
    max_bd = max(int(sf["back_days"]), int(sf["htf_back_days"]))

    ltp_map: Dict[str, float] = {}
    ltp_ver_key = f"_ltp_ver_{cache_label}"
    ltp_att_key = f"_ltp_attempted_{cache_label}"
    ltp_ver = int(st.session_state.get(ltp_ver_key, 0))
    if access_token:
        snap_key = f"_ltp_snap_{cache_label}"
        cached = st.session_state.get(snap_key, {})
        ltp_attempted: set = set(st.session_state.get(ltp_att_key, set()))
        missing_ltp_keys = [k for k in all_keys if k not in cached and k not in ltp_attempted]
        if fetch_live:
            fetch_keys = all_keys
        elif missing_ltp_keys:
            fetch_keys = missing_ltp_keys
        else:
            fetch_keys = []
        if fetch_keys:
            fetched = fetch_ltp(fetch_keys, access_token, provider=api_provider, ws_creds=ws_creds)
            ltp_attempted.update(fetch_keys)
            st.session_state[ltp_att_key] = ltp_attempted
            if fetched:
                save_ltp_cache(fetched)
                merged = dict(cached) if isinstance(cached, dict) else {}
                merged.update(fetched)
                st.session_state[snap_key] = merged
                ltp_map = merged
                ltp_ver += 1
                st.session_state[ltp_ver_key] = ltp_ver
            else:
                ltp_map = cached or load_ltp_cache()
                if not ltp_map:
                    st.warning(f"⚠️ Live LTP fetch from {api_provider} returned no data. Using latest candle close / Bhavcopy price.")
        else:
            ltp_map = cached
    else:
        ltp_map = load_ltp_cache()

    c_ctx = (cache_label, api_provider, sf["scan_tf"], sf["bo_period"], max_bd)
    c_store_key = f"_candles_{cache_label}"
    c_att_key = f"_candles_attempted_{cache_label}"
    c_ctx_key = f"_cctx_{cache_label}"
    c_ver_key = f"_candles_ver_{cache_label}"
    if st.session_state.get(c_ctx_key) != c_ctx:
        st.session_state[c_store_key] = {}
        st.session_state[c_att_key] = set()
        st.session_state[c_ctx_key] = c_ctx
        st.session_state[c_ver_key] = int(st.session_state.get(c_ver_key, 0)) + 1

    candle_map: Dict[str, pd.DataFrame] = dict(st.session_state.get(c_store_key, {}))
    attempted: set = set(st.session_state.get(c_att_key, set()))
    candle_ver = int(st.session_state.get(c_ver_key, 0))
    if use_candles and access_token and auto_fetch_candles:
        if fetch_live:
            candidates = instruments
        else:
            candidates = [i for i in instruments if i["symbol"] not in candle_map and i["symbol"] not in attempted]

        if sf.get("filter_ltp_on") and ltp_map:
            min_l = float(sf.get("filter_ltp_val", 0.0))
            candidates = [
                i for i in candidates
                if (ltp_map.get(i[key_field], 0.0) == 0.0) or (ltp_map.get(i[key_field], 0.0) >= min_l)
            ]

        if candidates:
            fetched_c = _fetch_candles_with_progress(
                candidates, access_token, api_provider,
                sf["scan_tf"], sf["bo_period"], max_bd, cache_label,
            )
            attempted.update(i["symbol"] for i in candidates)
            if fetched_c:
                candle_map.update(fetched_c)
                candle_ver += 1
                st.session_state[c_ver_key] = candle_ver
            st.session_state[c_store_key] = candle_map
            st.session_state[c_att_key] = attempted

    # Memoize computed indicator DataFrame so display/filter changes are instant
    cm_ver = _file_sig(FILES["CM_Bhavcopy"])
    res_sig = (
        cache_label,
        api_provider,
        tuple(i["symbol"] for i in instruments),
        _engine_params_sig(sf),
        candle_ver,
        ltp_ver,
        cm_ver,
        use_candles,
    )
    res_sig_key = f"_scan_sig_{cache_label}"
    res_df_key = f"_scan_df_{cache_label}"
    if (not fetch_live) and st.session_state.get(res_sig_key) == res_sig and res_df_key in st.session_state:
        return st.session_state[res_df_key]

    kwargs = _analyze_kwargs(sf)
    rows = []
    for inst in instruments:
        sym = inst["symbol"]
        nse_sym = inst["nse_symbol"]
        live_p = ltp_map.get(inst[key_field], 0.0)
        df_c = candle_map.get(sym)

        if df_c is not None and not df_c.empty:
            row = analyze_symbol_from_candles(
                symbol=sym,
                df_candles=df_c,
                live_ltp=live_p if live_p > 0 else None,
                **kwargs,
            )
        else:
            ohlc = cm_ohlc_map.get(nse_sym.upper()) or cm_ohlc_map.get(sym.upper())
            if ohlc:
                fallback_ltp = live_p if live_p > 0 else ohlc.get("last_price", ohlc["cur_close"])
                row = analyze_symbol_from_ohlc(
                    symbol=sym,
                    ltp=fallback_ltp,
                    prev_day_close=ohlc.get("prev_day_close"),
                    bo_prev_h=ohlc.get("bo_prev_h"),
                    bo_prev_l=ohlc.get("bo_prev_l"),
                )
            else:
                row = {"Symbol": sym, "HasData": False}
        rows.append(row)

    out_df = pd.DataFrame(rows)
    st.session_state[res_sig_key] = res_sig
    st.session_state[res_df_key] = out_df
    return out_df


def run_fo_jstt_scan(
    df_fo: pd.DataFrame,
    sf: Dict[str, Any],
    api_provider: str,
    access_token: str,
    ws_creds: Optional[Dict[str, str]],
    use_candles: bool,
    fetch_live: bool,
    auto_fetch_candles: bool = True,
) -> pd.DataFrame:
    if df_fo.empty:
        return pd.DataFrame()

    key_field = "upstox_key" if api_provider == "Upstox" else "definedge_key"
    all_keys = df_fo[key_field].dropna().unique().tolist()
    max_bd = max(int(sf["back_days"]), int(sf["htf_back_days"]))

    ltp_map: Dict[str, float] = {}
    fo_ltp_ver = int(st.session_state.get("_ltp_ver_fo", 0))
    if access_token:
        cached = st.session_state.get("_ltp_snap_fo", {})
        fo_ltp_attempted: set = set(st.session_state.get("_ltp_attempted_fo", set()))
        missing_ltp_keys = [k for k in all_keys if k not in cached and k not in fo_ltp_attempted]
        if fetch_live:
            fetch_keys = all_keys
        elif missing_ltp_keys:
            fetch_keys = missing_ltp_keys
        else:
            fetch_keys = []
        if fetch_keys:
            fetched = fetch_ltp(fetch_keys, access_token, provider=api_provider, ws_creds=ws_creds)
            fo_ltp_attempted.update(fetch_keys)
            st.session_state["_ltp_attempted_fo"] = fo_ltp_attempted
            if fetched:
                save_ltp_cache(fetched)
                merged_ltp = dict(cached) if isinstance(cached, dict) else {}
                merged_ltp.update(fetched)
                st.session_state["_ltp_snap_fo"] = merged_ltp
                ltp_map = merged_ltp
                fo_ltp_ver += 1
                st.session_state["_ltp_ver_fo"] = fo_ltp_ver
            else:
                ltp_map = cached or load_ltp_cache()
                if not ltp_map:
                    st.warning(f"⚠️ Live Option LTP fetch from {api_provider} returned no data. Using F&O Bhavcopy price.")
        else:
            ltp_map = cached
    else:
        ltp_map = load_ltp_cache()

    c_ctx = (api_provider, sf["scan_tf"], sf["bo_period"], max_bd)
    fo_c_ver = int(st.session_state.get("_fo_candles_ver", 0))
    if st.session_state.get("_fo_candle_ctx") != c_ctx:
        st.session_state["_fo_candles"] = {}
        st.session_state["_fo_candles_attempted"] = set()
        st.session_state["_fo_candle_ctx"] = c_ctx
        fo_c_ver += 1
        st.session_state["_fo_candles_ver"] = fo_c_ver

    fo_candle_map: Dict[str, pd.DataFrame] = dict(st.session_state.get("_fo_candles", {}))
    fo_attempted: set = set(st.session_state.get("_fo_candles_attempted", set()))
    if use_candles and access_token and auto_fetch_candles:
        recs = df_fo.to_dict("records")
        if fetch_live:
            target_recs = [r for r in recs if r.get(key_field)]
        else:
            target_recs = [
                r for r in recs
                if r.get(key_field) and r.get(key_field) not in fo_candle_map and r.get(key_field) not in fo_attempted
            ]
        seen_k = set()
        insts = []
        for rec in target_recs:
            k = rec.get(key_field)
            if not k or k in seen_k:
                continue
            seen_k.add(k)
            insts.append({
                "symbol": k,
                "upstox_key": rec["upstox_key"],
                "definedge_key": rec["definedge_key"],
            })
        if insts:
            fetched_c = _fetch_candles_with_progress(
                insts, access_token, api_provider,
                sf["scan_tf"], sf["bo_period"], max_bd, "options",
            )
            fo_attempted.update(i["symbol"] for i in insts)
            if fetched_c:
                fo_candle_map.update(fetched_c)
                fo_c_ver += 1
                st.session_state["_fo_candles_ver"] = fo_c_ver
            st.session_state["_fo_candles"] = fo_candle_map
            st.session_state["_fo_candles_attempted"] = fo_attempted

    # Memoize computed F&O indicator DataFrame so display/filter changes are instant
    fo_sig = (
        api_provider,
        tuple(all_keys),
        _engine_params_sig(sf),
        fo_c_ver,
        fo_ltp_ver,
        _file_sig(FILES["FO_Bhavcopy"]),
        use_candles,
    )
    if (not fetch_live) and st.session_state.get("_fo_scan_sig") == fo_sig and "_fo_scan_df" in st.session_state:
        return st.session_state["_fo_scan_df"]

    kwargs = _analyze_kwargs(sf)
    rows = []
    for rec in df_fo.to_dict("records"):
        k = rec.get(key_field, "")
        live_p = float(ltp_map.get(k, 0.0) or 0.0)
        last_p = float(rec.get("LastPrice", 0.0) or 0.0)
        cur_c = float(rec.get("CurClose", 0.0) or 0.0)
        ltp = live_p if live_p > 0 else (last_p if last_p > 0 else cur_c)
        df_c = fo_candle_map.get(k)

        if df_c is not None and not df_c.empty:
            res = analyze_symbol_from_candles(
                symbol=str(rec["Symbol"]),
                df_candles=df_c,
                live_ltp=live_p if live_p > 0 else None,
                **kwargs,
            )
        else:
            res = analyze_symbol_from_ohlc(
                symbol=str(rec["Symbol"]),
                ltp=ltp,
                prev_day_close=float(rec.get("PrevDayClose", cur_c)),
                bo_prev_h=float(rec.get("BO_PrevHigh", np.nan)),
                bo_prev_l=float(rec.get("BO_PrevLow", np.nan)),
            )

        res["OptionType"] = rec["OptionType"]
        res["StrikePrice"] = float(rec["StrikePrice"])
        res["Lot Size"] = int(rec.get("Lot Size", 0) or 0)
        for col in ("Tradingview Scrip", "Trade Point Scrip", "Broker Scrip"):
            if col in rec:
                res[col] = rec[col]
        rows.append(res)

    out_df = pd.DataFrame(rows)
    st.session_state["_fo_scan_sig"] = fo_sig
    st.session_state["_fo_scan_df"] = out_df
    return out_df


# =====================================================================
# AUTH & LEFT SIDEBAR
# =====================================================================
def has_secret(key: str) -> bool:
    try:
        return key in st.secrets
    except st.errors.StreamlitSecretNotFoundError:
        return False


def _render_manual_upload(target_key: str, label: str, widget_key: str, success_label: str, accept_multiple: bool = False) -> None:
    session_key = f"_last_upload_{widget_key}"
    msg_key = f"_upload_msg_{widget_key}"
    with st.expander("Manual Upload", expanded=False):
        if msg_key in st.session_state:
            st.success(st.session_state.pop(msg_key))
        uploaded = st.file_uploader(
            label, type=["csv", "zip"], accept_multiple_files=accept_multiple, key=widget_key
        )
        if not uploaded:
            st.session_state.pop(session_key, None)
            return
        files = uploaded if isinstance(uploaded, list) else [uploaded]
        sig = tuple(getattr(f, "file_id", getattr(f, "name", "")) for f in files)
        if st.session_state.get(session_key) == sig:
            return
        csv_bytes, csv_name = process_uploaded_files(uploaded)
        if csv_bytes:
            os.makedirs("data", exist_ok=True)
            with open(FILES[target_key], "wb") as f:
                f.write(csv_bytes)
            if csv_name:
                save_meta(target_key, csv_name)
            st.session_state[session_key] = sig
            st.session_state[msg_key] = f"{success_label} updated from {csv_name or 'uploaded file'}!"
            st.rerun()


is_client_view = has_secret("UPSTOX_ACCESS_TOKEN") or (
    has_secret("DEFINEDGE_API_TOKEN") and has_secret("DEFINEDGE_API_SECRET")
)

if is_client_view:
    if has_secret("DEFINEDGE_API_TOKEN") and has_secret("DEFINEDGE_API_SECRET"):
        api_provider = "Definedge"
        api_token = str(st.secrets["DEFINEDGE_API_TOKEN"]).strip()
        api_secret = str(st.secrets["DEFINEDGE_API_SECRET"]).strip()
        access_token = st.session_state.get("definedge_session_key", "")
        ws_creds = st.session_state.get("definedge_ws_creds", {})
        if not access_token:
            render_header()
            st.info("🔒 Definedge Authentication Required")
            if "definedge_otp_token" not in st.session_state:
                if st.button("Request Login OTP"):
                    otp_token, msg = login_definedge_step1(api_token, api_secret)
                    if otp_token:
                        st.session_state["definedge_otp_token"] = otp_token
                        st.rerun()
                    else:
                        st.error(msg)
            else:
                manual_otp = st.text_input("Enter 6-Digit OTP", max_chars=6)
                c1, c2 = st.columns([1, 4])
                if c1.button("Verify & Login"):
                    session_data, msg = login_definedge_step2(
                        api_token, api_secret, st.session_state["definedge_otp_token"], manual_otp
                    )
                    if session_data:
                        st.session_state["definedge_session_key"] = session_data["api_session_key"]
                        st.session_state["definedge_ws_creds"] = session_data
                        st.rerun()
                    else:
                        st.error(msg)
                if c2.button("Cancel / Resend"):
                    st.session_state.pop("definedge_otp_token", None)
                    st.rerun()
            st.stop()
    else:
        api_provider = "Upstox"
        access_token = st.secrets.get("UPSTOX_ACCESS_TOKEN", "")
        ws_creds = {}

    use_candles = True
    target_expiry_idx = 0
    auto_refresh = True
    refresh_interval = 30
else:
    with st.sidebar:
        st.title("⚙️ Control Panel")
        creds = load_api_creds()
        default_provider_idx = 1 if (creds.get("upstox_token") and not creds.get("definedge_session_key")) else 0
        api_provider = st.radio("API Provider", ["Definedge", "Upstox"], index=default_provider_idx, horizontal=True)

        if api_provider == "Upstox":
            saved_tok = creds.get("upstox_token", "")
            access_token = st.text_input("Upstox Access Token", value=saved_tok, type="password")
            ws_creds = {}
            if access_token != saved_tok:
                creds["upstox_token"] = access_token
                save_api_creds(creds)
        else:
            saved_dt = creds.get("definedge_token", "")
            saved_ds = creds.get("definedge_secret", "")
            api_token = st.text_input("Definedge API Token", value=saved_dt, type="password").strip()
            api_secret = st.text_input("Definedge API Secret", value=saved_ds, type="password").strip()
            if api_token != saved_dt or api_secret != saved_ds:
                creds.update({
                    "definedge_token": api_token, "definedge_secret": api_secret,
                    "definedge_session_key": "", "definedge_uid": "",
                    "definedge_actid": "", "definedge_susertoken": "",
                })
                save_api_creds(creds)
                st.session_state.pop("definedge_otp_token", None)

            access_token = creds.get("definedge_session_key", "")
            ws_creds = {
                "uid": creds.get("definedge_uid", ""),
                "actid": creds.get("definedge_actid", ""),
                "susertoken": creds.get("definedge_susertoken", ""),
            }

            if api_token and api_secret and not access_token:
                if "definedge_otp_token" not in st.session_state:
                    if st.button("Send OTP", use_container_width=True):
                        with st.spinner("Requesting OTP..."):
                            otp_token, msg = login_definedge_step1(api_token, api_secret)
                        if otp_token:
                            st.session_state["definedge_otp_token"] = otp_token
                            st.success("OTP Sent!")
                            time.sleep(0.8)
                            st.rerun()
                        else:
                            st.error(msg)
                else:
                    manual_otp = st.text_input("Enter 6-Digit OTP", max_chars=6)
                    b1, b2 = st.columns(2)
                    if b1.button("Verify OTP", use_container_width=True):
                        session_data, msg = login_definedge_step2(
                            api_token, api_secret, st.session_state["definedge_otp_token"], manual_otp
                        )
                        if session_data:
                            creds.update({
                                "definedge_session_key": session_data["api_session_key"],
                                "definedge_uid": session_data.get("uid", ""),
                                "definedge_actid": session_data.get("actid", ""),
                                "definedge_susertoken": session_data.get("susertoken", ""),
                            })
                            save_api_creds(creds)
                            st.session_state.pop("definedge_otp_token", None)
                            st.success("Logged In!")
                            time.sleep(0.8)
                            st.rerun()
                        else:
                            st.error(msg)
                    if b2.button("Resend", use_container_width=True):
                        st.session_state.pop("definedge_otp_token", None)
                        st.rerun()
            elif access_token:
                st.success("Connected to Definedge ✅")
                if st.button("Logout of Definedge", use_container_width=True):
                    creds.update({
                        "definedge_session_key": "", "definedge_uid": "",
                        "definedge_actid": "", "definedge_susertoken": "",
                    })
                    save_api_creds(creds)
                    st.rerun()

        use_candles = st.checkbox(
            "Fetch Intraday Candles (JSTT / SM / CR / BO)",
            value=True,
            help="Fetches OHLCV candles from Upstox/Definedge for full JSTT Cloud, Meter Line, SM, CR, and BO calculations.",
        )

        st.markdown("---")
        st.header("Data Management")
        if st.button("⚡ Refresh Live Data", use_container_width=True):
            st.session_state["force_refresh_js"] = True
            st.rerun()

        st.subheader("NSE Instrument JSON")
        if st.button("🔄 Download Latest", use_container_width=True):
            with st.spinner("Downloading NSE.json..."):
                ok, msg = download_nse_json()
            if ok:
                st.session_state["nse_json_checked_date"] = get_ist_now().strftime("%Y-%m-%d")
                st.success(msg)
                st.rerun()
            else:
                st.error(msg)
        meta = load_meta()
        if "NSE_JSON" in meta and os.path.exists(NSE_JSON_PATH):
            st.caption(f"📅 NSE.json: {meta['NSE_JSON']}")

        today_ist = get_ist_now().date()

        st.subheader("1. Equity (CM) Bhavcopy")
        cm_d, cm_b = st.columns([1.3, 1.0])
        cm_date = cm_d.date_input("CM Date", value=today_ist - timedelta(days=1), max_value=today_ist, key="cm_pick_date", label_visibility="collapsed")
        if cm_b.button("📥 Fetch", key="fetch_cm_btn", use_container_width=True):
            with st.spinner("Fetching NSE CM Bhavcopy..."):
                found, raw, label = fetch_single_nse_bhavcopy(cm_date, segment="CM")
            if raw:
                os.makedirs("data", exist_ok=True)
                with open(FILES["CM_Bhavcopy"], "wb") as f:
                    f.write(raw)
                save_meta("CM_Bhavcopy", label)
                st.success(f"CM Bhavcopy loaded: {label}")
                st.rerun()
            else:
                st.error("No CM Bhavcopy found.")
        _render_manual_upload("CM_Bhavcopy", "Upload NSE CM Bhavcopy (CSV/ZIP)", "cm_up", "CM Bhavcopy", accept_multiple=True)
        meta = load_meta()
        if "CM_Bhavcopy" in meta and os.path.exists(FILES["CM_Bhavcopy"]):
            st.caption(f"📅 CM Data: {meta['CM_Bhavcopy']}")

        st.subheader("2. Options Bhavcopy (F&O)")
        expiry_type = st.radio("Expiry", ["Current Month", "Next Month"], index=0, horizontal=True)
        target_expiry_idx = 0 if expiry_type == "Current Month" else 1

        sc_d, sc_b = st.columns([1.3, 1.0])
        strike_date = sc_d.date_input("Strike Date", value=today_ist - timedelta(days=1), max_value=today_ist, key="fo_strike_date", label_visibility="collapsed")
        if sc_b.button("📥 Strike", key="fetch_strike_btn", use_container_width=True):
            with st.spinner("Fetching Strike Selection..."):
                found, raw, label = fetch_single_nse_bhavcopy(strike_date, segment="FO")
            if raw:
                os.makedirs("data", exist_ok=True)
                with open(FILES["Strike_Selection"], "wb") as f:
                    f.write(raw)
                save_meta("Strike_Selection", label)
                st.success(f"Strike Selection: {label}")
                st.rerun()
            else:
                st.error("No F&O Bhavcopy found.")
        _render_manual_upload("Strike_Selection", "Upload Strike Selection (CSV/ZIP)", "fo_strike_up", "Strike Selection")
        meta = load_meta()
        if "Strike_Selection" in meta and os.path.exists(FILES["Strike_Selection"]):
            st.caption(f"📅 Strike Data: {meta['Strike_Selection']}")

        fo_range = st.date_input(
            "F&O OHLC Date / Range",
            value=(today_ist - timedelta(days=7), today_ist - timedelta(days=1)),
            max_value=today_ist,
            key="fo_range_pick",
        )
        if st.button("📥 Fetch F&O Range", key="fetch_fo_range_btn", use_container_width=True):
            if isinstance(fo_range, (list, tuple)):
                sd = fo_range[0]
                ed = fo_range[1] if len(fo_range) > 1 else sd
            else:
                sd = ed = fo_range
            with st.spinner(f"Fetching F&O Bhavcopy ({sd} to {ed})..."):
                raw, label, err = fetch_nse_bhavcopy_range(sd, ed, segment="FO")
            if raw:
                os.makedirs("data", exist_ok=True)
                with open(FILES["FO_Bhavcopy"], "wb") as f:
                    f.write(raw)
                save_meta("FO_Bhavcopy", label)
                st.success(f"F&O Data: {label}")
                st.rerun()
            else:
                st.error(err)
        _render_manual_upload("FO_Bhavcopy", "Upload F&O Bhavcopy (CSV/ZIP)", "fo_bhav_up", "F&O Bhavcopy", accept_multiple=True)
        meta = load_meta()
        if "FO_Bhavcopy" in meta and os.path.exists(FILES["FO_Bhavcopy"]):
            st.caption(f"📅 F&O Data: {meta['FO_Bhavcopy']}")

        st.markdown("---")
        st.header("Auto Refresh")
        auto_refresh = st.checkbox("Enable Auto-Refresh", value=False)
        refresh_interval = st.slider("Refresh Interval (sec)", min_value=15, max_value=180, value=60)


# =====================================================================
# MAIN DASHBOARD
# =====================================================================
ensure_fresh_nse_json()
eq_df, idx_df, fo_json_df = load_nse_instruments()

if eq_df.empty and idx_df.empty and fo_json_df.empty:
    render_header(provider=api_provider, is_live=bool(access_token))
    st.error("Critical Error: NSE.json could not be loaded. Click 'Download Latest' in the sidebar.")
    st.stop()

run_every = refresh_interval if auto_refresh else None
force_refresh = st.session_state.pop("force_refresh_js", False)
st.session_state["_outer_ran"] = True

pre_sf = st.session_state.get("js_filters", dict(DEFAULT_FILTERS))
header_target_exp = None
strike_file_hdr = FILES["Strike_Selection"] if os.path.exists(FILES["Strike_Selection"]) else None
if not fo_json_df.empty and os.path.exists(FILES["FO_Bhavcopy"]):
    _, header_target_exp, _ = _cached_fo_bhavcopy(
        FILES["FO_Bhavcopy"],
        _file_sig(FILES["FO_Bhavcopy"]),
        strike_file_hdr,
        _file_sig(strike_file_hdr),
        _file_sig(NSE_JSON_PATH),
        target_expiry_idx,
        pre_sf["bo_period"],
        fo_json_df,
    )

htf_candles, htf_target = compute_htfsma_length(
    pre_sf["scan_tf"],
    htf_len_base=int(pre_sf["htf_len_base"]),
    htf_use_dynamic=bool(pre_sf["htf_use_dynamic"]),
    htf_manual_tf=str(pre_sf["htf_manual_tf"]),
)
htf_badge = f"{htf_target} ({htf_candles} bars)" if htf_candles else f"{htf_target} (N/A)"
mode_label = "OHLCV Candles + LTP" if (use_candles and access_token) else "Bhavcopy / EOD"

render_header(
    provider=api_provider,
    is_live=bool(access_token),
    data_mode=mode_label,
    htf_info=htf_badge,
    target_exp=header_target_exp,
)

tab_fo, tab_eq = st.tabs(
    ["⚡ Options", "📈 Spot & Indices"],
    key="main_section_tabs",
    on_change="rerun",
)
is_options_tab = (st.session_state.get("main_section_tabs") or "⚡ Options") == "⚡ Options"
sf = render_filter_sidebar(show_options_controls=is_options_tab)

with tab_eq:
    if not is_options_tab:
        @st.fragment(run_every=run_every)
        def render_eq_tab() -> None:
            outer_ran = st.session_state.pop("_outer_ran", False)
            should_fetch = force_refresh or (not outer_ran) or (not st.session_state.get("_eq_loaded_once", False))
            st.session_state["_eq_loaded_once"] = True

            cur_sf = st.session_state.get("js_filters", dict(DEFAULT_FILTERS))
            cm_path = FILES["CM_Bhavcopy"]
            cm_ohlc_map = _cached_cm_ohlc(cm_path, _file_sig(cm_path), cur_sf["bo_period"])

            if not access_token and not cm_ohlc_map:
                st.warning(
                    "No live API session and no CM Bhavcopy loaded. Log in via Definedge/Upstox "
                    "OR click Fetch under '1. Equity (CM) Bhavcopy' in the sidebar."
                )
                return

            if cur_sf["show_stock_tb"]:
                if cur_sf.get("use_stock_group", False):
                    _spot_opts = ["All Spot", "Selected Group"]
                    _spot_saved = st.session_state.get("_spot_scope_choice", "Selected Group")
                    spot_scope = st.radio(
                        "Spot Scope",
                        options=_spot_opts,
                        index=_spot_opts.index(_spot_saved) if _spot_saved in _spot_opts else 1,
                        horizontal=True,
                        format_func=lambda x: f"Selected Group ({cur_sf['group_sel']})" if x == "Selected Group" else x,
                        on_change=lambda: st.session_state.__setitem__("_spot_scope_choice", st.session_state.get("spot_scope_radio_grp", "Selected Group")),
                        key="spot_scope_radio_grp",
                        label_visibility="collapsed",
                    )
                else:
                    spot_scope = st.radio(
                        "Spot Scope",
                        options=["All Spot"],
                        index=0,
                        horizontal=True,
                        key="spot_scope_radio_all",
                        label_visibility="collapsed",
                    )
                use_spot_group = spot_scope == "Selected Group"
                if use_spot_group:
                    stock_syms = _get_group_symbols(cur_sf["group_sel"])
                    scope_label = cur_sf["group_sel"]
                else:
                    stock_syms = _get_all_fo_stock_symbols(fo_json_df)
                    scope_label = "All Spot"

                inst_cache_sig = (_file_sig(NSE_JSON_PATH), tuple(stock_syms))
                if st.session_state.get("_stock_inst_sig") != inst_cache_sig:
                    st.session_state["_stock_inst_list"] = resolve_stock_instruments(stock_syms, eq_df)
                    st.session_state["_stock_inst_sig"] = inst_cache_sig
                stock_insts = st.session_state["_stock_inst_list"]

                df_stocks = run_equity_index_scan(
                    stock_insts, cur_sf, api_provider, access_token, ws_creds,
                    use_candles=use_candles, cm_ohlc_map=cm_ohlc_map,
                    fetch_live=should_fetch, cache_label="stocks",
                    auto_fetch_candles=True,
                )

                loaded_spot_c = st.session_state.get("_candles_stocks", {})
                spot_ltp_map = st.session_state.get("_ltp_snap_stocks", {})
                key_field = "upstox_key" if api_provider == "Upstox" else "definedge_key"
                visible_insts = stock_insts
                if cur_sf.get("filter_ltp_on") and spot_ltp_map:
                    min_l = float(cur_sf.get("filter_ltp_val", 0.0))
                    visible_insts = [
                        i for i in stock_insts
                        if (spot_ltp_map.get(i[key_field], 0.0) == 0.0) or (spot_ltp_map.get(i[key_field], 0.0) >= min_l)
                    ]
                missing_spot = [i for i in visible_insts if i["symbol"] not in loaded_spot_c]
                loaded_spot_cnt = sum(1 for i in visible_insts if i["symbol"] in loaded_spot_c)

                if not use_spot_group or cur_sf["group_sel"] == "All Groups":
                    sc1, sc2 = st.columns([4.2, 1.8], vertical_alignment="center")
                    sc1.caption(
                        f"Scope: **{scope_label}** ({len(visible_insts)}/{len(stock_insts)} matching LTP) · TF: **{cur_sf['scan_tf']}** · "
                        f"Candles loaded: **{loaded_spot_cnt}/{len(visible_insts)}**"
                    )
                    if access_token and missing_spot and sc2.button(
                        f"↻ Retry Missing ({len(missing_spot)})",
                        key="spot_scan_candles_btn",
                        use_container_width=True,
                    ):
                        bd_max = max(int(cur_sf["back_days"]), int(cur_sf["htf_back_days"]))
                        fetched_c = _fetch_candles_with_progress(
                            missing_spot, access_token, api_provider,
                            cur_sf["scan_tf"], cur_sf["bo_period"], bd_max, "stocks",
                        )
                        merged_c = dict(loaded_spot_c)
                        merged_c.update(fetched_c)
                        st.session_state["_candles_stocks"] = merged_c
                        st.session_state["_candles_ver_stocks"] = int(st.session_state.get("_candles_ver_stocks", 0)) + 1
                        st.rerun()

                _render_kpis(df_stocks, cur_sf, scope_label=scope_label)
                _render_styled_table(
                    f"STOCKS: {scope_label}  |  TF: {cur_sf['scan_tf']}",
                    df_stocks, cur_sf, key_prefix="js_stocks", include_fo_cols=False,
                )

            if cur_sf["show_idx_tb"]:
                idx_cache_sig = _file_sig(NSE_JSON_PATH)
                if st.session_state.get("_idx_inst_sig") != idx_cache_sig:
                    st.session_state["_idx_inst_list"] = resolve_index_instruments(idx_df)
                    st.session_state["_idx_inst_sig"] = idx_cache_sig
                idx_insts = st.session_state["_idx_inst_list"]
                idx_sf = dict(cur_sf, filter_ltp_on=False)
                df_idx = run_equity_index_scan(
                    idx_insts, idx_sf, api_provider, access_token, ws_creds,
                    use_candles=use_candles, cm_ohlc_map={},
                    fetch_live=should_fetch, cache_label="indices",
                )
                if not cur_sf["show_stock_tb"] and not df_idx.empty:
                    _render_kpis(df_idx, idx_sf, scope_label="Sector Indices")
                _render_styled_table(
                    f"INDICES  |  TF: {cur_sf['scan_tf']}",
                    df_idx, idx_sf, key_prefix="js_indices", include_fo_cols=False,
                )

        render_eq_tab()

with tab_fo:
    if is_options_tab:
        if not os.path.exists(FILES["FO_Bhavcopy"]):
            st.info("Fetch or upload '2. Options Bhavcopy (F&O)' in the sidebar to run JSTT scanning on options.")
        else:
            strike_file = FILES["Strike_Selection"] if os.path.exists(FILES["Strike_Selection"]) else None
            df_fo, target_exp, _ = _cached_fo_bhavcopy(
                FILES["FO_Bhavcopy"],
                _file_sig(FILES["FO_Bhavcopy"]),
                strike_file,
                _file_sig(strike_file),
                _file_sig(NSE_JSON_PATH),
                target_expiry_idx,
                sf["bo_period"],
                fo_json_df,
            )
            if df_fo.empty:
                st.warning("No ATM option rows matched between F&O Bhavcopy and NSE.json.")
            else:
                @st.fragment(run_every=run_every)
                def render_fo_tab() -> None:
                    outer_ran = st.session_state.pop("_outer_ran", False)
                    should_fetch_fo = force_refresh or (not outer_ran) or (not st.session_state.get("_fo_loaded_once", False))
                    st.session_state["_fo_loaded_once"] = True

                    cur_sf = st.session_state.get("js_filters", dict(DEFAULT_FILTERS))
                    fo_sf = dict(cur_sf, filter_ltp_on=False)

                    if fo_sf.get("use_stock_group", False):
                        _fo_opts = ["All F&O", "Selected Group"]
                        _fo_saved = st.session_state.get("_fo_scope_choice", "Selected Group")
                        opt_scope = st.radio(
                            "Options Scope",
                            options=_fo_opts,
                            index=_fo_opts.index(_fo_saved) if _fo_saved in _fo_opts else 1,
                            horizontal=True,
                            format_func=lambda x: f"Selected Group ({fo_sf['group_sel']})" if x == "Selected Group" else x,
                            on_change=lambda: st.session_state.__setitem__("_fo_scope_choice", st.session_state.get("fo_scope_radio_grp", "Selected Group")),
                            key="fo_scope_radio_grp",
                            label_visibility="collapsed",
                        )
                    else:
                        opt_scope = st.radio(
                            "Options Scope",
                            options=["All F&O"],
                            index=0,
                            horizontal=True,
                            key="fo_scope_radio_all",
                            label_visibility="collapsed",
                        )
                    use_group_scope = opt_scope == "Selected Group"
                    if use_group_scope and fo_sf["group_sel"] != "All Groups":
                        grp_syms = set(_get_group_symbols(fo_sf["group_sel"]))
                        scoped_df = df_fo[df_fo["Symbol"].isin(grp_syms)].copy()
                    else:
                        scoped_df = df_fo.copy()

                    ms_raw = str(fo_sf.get("min_strike", "")).strip()
                    if ms_raw and "StrikePrice" in scoped_df.columns:
                        try:
                            scoped_df = scoped_df[scoped_df["StrikePrice"] >= float(ms_raw)]
                        except ValueError:
                            pass
                    ml_raw = str(fo_sf.get("max_lot", "")).strip()
                    if ml_raw and "Lot Size" in scoped_df.columns:
                        try:
                            scoped_df = scoped_df[scoped_df["Lot Size"] <= float(ml_raw)]
                        except ValueError:
                            pass

                    df_res = run_fo_jstt_scan(
                        scoped_df, fo_sf, api_provider, access_token, ws_creds,
                        use_candles=use_candles,
                        fetch_live=should_fetch_fo,
                        auto_fetch_candles=True,
                    )
                    exp_str = target_exp.strftime("%d-%b-%Y") if target_exp is not None else ""

                    key_field = "upstox_key" if api_provider == "Upstox" else "definedge_key"
                    loaded_c = st.session_state.get("_fo_candles", {})
                    scoped_keys = scoped_df[key_field].dropna().unique().tolist()
                    loaded_cnt = sum(1 for k in scoped_keys if k in loaded_c)
                    missing_recs = [
                        rec for rec in scoped_df.to_dict("records")
                        if rec.get(key_field) and rec.get(key_field) not in loaded_c
                    ]

                    fc1, fc2 = st.columns([4.2, 1.8], vertical_alignment="center")
                    fc1.markdown(
                        f'<div class="js-meta-row">'
                        f'<span>TF: <strong>{fo_sf["scan_tf"]}</strong> · '
                        f'BO ({fo_sf["bo_period"]}, ≥{fo_sf["c_size_pct_val"]:.2f}% body) · '
                        f'Candles loaded: <strong>{loaded_cnt}/{len(scoped_keys)}</strong></span>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
                    if access_token and missing_recs and fc2.button(
                        f"↻ Retry Empty ({len(missing_recs)})",
                        key="fo_scan_candles_btn",
                        use_container_width=True,
                    ):
                        bd_max = max(int(fo_sf["back_days"]), int(fo_sf["htf_back_days"]))
                        seen_k = set()
                        insts = []
                        for rec in missing_recs:
                            k = rec[key_field]
                            if k in seen_k:
                                continue
                            seen_k.add(k)
                            insts.append({
                                "symbol": k,
                                "upstox_key": rec["upstox_key"],
                                "definedge_key": rec["definedge_key"],
                            })
                        cmap = _fetch_candles_with_progress(
                            insts, access_token, api_provider,
                            fo_sf["scan_tf"], fo_sf["bo_period"], bd_max, "options",
                        )
                        merged_c = dict(st.session_state.get("_fo_candles", {}))
                        merged_c.update(cmap)
                        st.session_state["_fo_candles"] = merged_c
                        st.session_state["_fo_candles_ver"] = int(st.session_state.get("_fo_candles_ver", 0)) + 1
                        st.rerun()

                    layout_view = fo_sf.get("layout", "↔️ Split")
                    if layout_view == "↔️ Split":
                        c1, c2 = st.columns(2)
                        with c1:
                            _render_styled_table(
                                "📈 Calls (CE)", df_res[df_res["OptionType"] == "CE"],
                                fo_sf, key_prefix="js_fo_ce", include_fo_cols=True,
                            )
                        with c2:
                            _render_styled_table(
                                "📉 Puts (PE)", df_res[df_res["OptionType"] == "PE"],
                                fo_sf, key_prefix="js_fo_pe", include_fo_cols=True,
                            )
                    elif layout_view == "📈 CE Max":
                        _render_styled_table(
                            "📈 Calls (CE)", df_res[df_res["OptionType"] == "CE"],
                            fo_sf, key_prefix="js_fo_ce", include_fo_cols=True,
                        )
                    elif layout_view == "📉 PE Max":
                        _render_styled_table(
                            "📉 Puts (PE)", df_res[df_res["OptionType"] == "PE"],
                            fo_sf, key_prefix="js_fo_pe", include_fo_cols=True,
                        )

                render_fo_tab()
