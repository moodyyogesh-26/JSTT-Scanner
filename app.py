"""JSTT Scanner — Streamlit Multi-Asset JSTT Scanner v7.0.

Combines Camarilla Filter / Q-Trend Filter's Definedge & Upstox auth, live LTP
(WebSocket + REST), daily NSE.json auto-updater, and NSE Bhavcopy fetchers/uploaders
with the full JSTT Scanner v7.0 (JSTT-SM.txt) Pine Script v6 logic for Spot,
Indices, and ATM Options.
"""

from __future__ import annotations

import base64
import html as html_lib
import json
import os
import time
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd
import streamlit as st

from broker_api import (
    fetch_candles_batch,
    fetch_ltp,
    get_aliceblue_login_url,
    login_aliceblue_get_session,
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
    SMMA_FAST_LEN,
    SMMA_SLOW_LEN,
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
        "green_bg": "rgba(16, 185, 129, 0.12)",
        "red_bg": "rgba(239, 68, 68, 0.12)",
        "gray_bg": "rgba(148, 163, 184, 0.20)",
        "yellow_bg": "rgba(250, 204, 21, 0.24)",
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
        "green_bg": "rgba(16, 185, 129, 0.18)",
        "red_bg": "rgba(239, 68, 68, 0.18)",
        "gray_bg": "rgba(148, 163, 184, 0.22)",
        "yellow_bg": "rgba(250, 204, 21, 0.24)",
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
    ready_badge_svg = (
        "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24'%3E"
        "%3Cdefs%3E%3ClinearGradient id='g' x1='0%25' y1='0%25' x2='100%25' y2='100%25'%3E"
        "%3Cstop offset='0%25' stop-color='%2334d399'/%3E%3Cstop offset='100%25' stop-color='%23059669'/%3E"
        "%3C/linearGradient%3E%3C/defs%3E"
        "%3Cpath fill='url(%23g)' d='M23 12l-2.44-2.79.34-3.69-3.61-.82-1.89-3.2L12 2.96 8.6 1.5 "
        "6.71 4.69 3.1 5.5l.34 3.7L1 12l2.44 2.79-.34 3.7 3.61.82 1.89 3.2L12 21.04l3.4 1.46 "
        "1.89-3.2 3.61-.82-.34-3.69L23 12z'/%3E"
        "%3Cpath fill='none' stroke='%23ffffff' stroke-width='2.4' stroke-linecap='round' "
        "stroke-linejoin='round' d='M8.6 12.3l2.3 2.3 4.8-5'/%3E%3C/svg%3E"
    )
    badge_selectors = []
    if os.path.exists(FILES["FO_Bhavcopy"]):
        badge_selectors.append(".st-key-chk_ctrl_options_uploads label p")
    if os.path.exists(FILES["CM_Bhavcopy"]):
        badge_selectors.append(".st-key-chk_ctrl_spot_uploads label p")
    ready_badge_css = ""
    if badge_selectors:
        p_sel = ", ".join(badge_selectors)
        after_sel = ", ".join(f"{s}::after" for s in badge_selectors)
        ready_badge_css = (
            f"{p_sel} {{ display: inline-flex !important; align-items: center !important; gap: 7px !important; }}\n"
            f"{after_sel} {{ content: ''; display: inline-block; width: 18px; height: 18px; flex-shrink: 0; "
            f"background-image: url(\"{ready_badge_svg}\"); background-size: contain; background-repeat: no-repeat; "
            f"filter: drop-shadow(0 1px 4px rgba(16, 185, 129, 0.45)); }}"
        )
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
    @media (min-width: 700px) {{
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
    .st-key-hdr_row_js_indices,
    .st-key-hdr_row_js_hawkeye {{
        display: flex !important;
        flex-direction: row !important;
        flex-wrap: nowrap !important;
        align-items: center !important;
        gap: 8px !important;
        width: 100% !important;
        margin: 0.15rem 0 -0.4rem 0 !important;
    }}
    .st-key-js_tabs_refresh_bar {{
        display: flex !important;
        flex-direction: row !important;
        justify-content: flex-end !important;
        align-items: center !important;
        height: 0 !important;
        overflow: visible !important;
        margin: 0 0 -1rem 0 !important;
        padding: 0 !important;
        position: relative !important;
        z-index: 25 !important;
    }}
    .st-key-js_tabs_refresh_bar > div {{
        width: auto !important;
        flex: 0 0 auto !important;
    }}
    .st-key-js_tabs_refresh_bar div[data-testid="stButton"] {{
        margin: 0 !important;
        transform: translateY(40px) !important;
    }}
    .st-key-js_tabs_refresh_bar div[data-testid="stButton"] > button {{
        height: 28px !important;
        min-height: 28px !important;
        padding: 0 12px !important;
        font-size: 12px !important;
        font-weight: 700 !important;
        border-radius: 8px !important;
        white-space: nowrap !important;
        border: 1px solid {t['border']} !important;
        background: {t['surface']} !important;
        color: {t['text']} !important;
        box-shadow: 0 1px 3px rgba(15,23,42,0.06) !important;
    }}
    .st-key-js_tabs_refresh_bar div[data-testid="stButton"] > button:hover {{
        border-color: #2563eb !important;
        color: #2563eb !important;
    }}
    .st-key-hdr_row_js_fo_ce > [data-testid="stElementContainer"],
    .st-key-hdr_row_js_fo_pe > [data-testid="stElementContainer"],
    .st-key-hdr_row_js_stocks > [data-testid="stElementContainer"],
    .st-key-hdr_row_js_indices > [data-testid="stElementContainer"],
    .st-key-hdr_row_js_hawkeye > [data-testid="stElementContainer"] {{
        margin: 0 !important;
        padding: 0 !important;
        display: flex !important;
        align-items: center !important;
    }}
    .st-key-hdr_row_js_fo_ce > [data-testid="stElementContainer"]:first-child,
    .st-key-hdr_row_js_fo_pe > [data-testid="stElementContainer"]:first-child,
    .st-key-hdr_row_js_stocks > [data-testid="stElementContainer"]:first-child,
    .st-key-hdr_row_js_indices > [data-testid="stElementContainer"]:first-child,
    .st-key-hdr_row_js_hawkeye > [data-testid="stElementContainer"]:first-child {{
        flex: 1 1 0% !important;
        width: auto !important;
        min-width: 0 !important;
    }}
    .st-key-hdr_row_js_fo_ce > [data-testid="stElementContainer"]:last-child,
    .st-key-hdr_row_js_fo_pe > [data-testid="stElementContainer"]:last-child,
    .st-key-hdr_row_js_stocks > [data-testid="stElementContainer"]:last-child,
    .st-key-hdr_row_js_indices > [data-testid="stElementContainer"]:last-child,
    .st-key-hdr_row_js_hawkeye > [data-testid="stElementContainer"]:last-child {{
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
    .st-key-hdr_row_js_indices [data-testid="stMarkdownContainer"],
    .st-key-hdr_row_js_hawkeye [data-testid="stMarkdown"],
    .st-key-hdr_row_js_hawkeye [data-testid="stMarkdownContainer"] {{
        margin: 0 !important;
        padding: 0 !important;
        width: 100% !important;
        display: flex !important;
        align-items: center !important;
    }}
    .st-key-hdr_row_js_fo_ce div[data-testid="stDownloadButton"],
    .st-key-hdr_row_js_fo_pe div[data-testid="stDownloadButton"],
    .st-key-hdr_row_js_stocks div[data-testid="stDownloadButton"],
    .st-key-hdr_row_js_indices div[data-testid="stDownloadButton"],
    .st-key-hdr_row_js_hawkeye div[data-testid="stDownloadButton"] {{
        margin: 0 !important;
        padding: 0 !important;
        display: flex !important;
        align-items: center !important;
        flex: 0 0 auto !important;
    }}
    .st-key-hdr_row_js_fo_ce div[data-testid="stDownloadButton"] button,
    .st-key-hdr_row_js_fo_pe div[data-testid="stDownloadButton"] button,
    .st-key-hdr_row_js_stocks div[data-testid="stDownloadButton"] button,
    .st-key-hdr_row_js_indices div[data-testid="stDownloadButton"] button,
    .st-key-hdr_row_js_hawkeye div[data-testid="stDownloadButton"] button {{
        height: 44px !important;
        min-height: 44px !important;
        max-height: 44px !important;
        line-height: 1 !important;
        padding: 0 14px !important;
        margin: 0 !important;
        display: inline-flex !important;
        align-items: center !important;
        justify-content: center !important;
        box-sizing: border-box !important;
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
    {ready_badge_css}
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
        f'<div class="js-subtitle">Catch the Shift Before the Move · Strength, Cloud &amp; Breakouts · Options · Spot &amp; Indices</div>'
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
    "smma_fast_len": SMMA_FAST_LEN,
    "smma_slow_len": SMMA_SLOW_LEN,
    # Hover Chart Settings (chart look.txt + black/white candles + JSTT-SM pane)
    "hc_enabled": True,
    "hc_bars": 60,
    "hc_width": 560,
    "hc_cloud_opacity": 45,
    "hc_show_cloud": True,
    "hc_show_smma": False,
    "hc_show_htfsma": True,
    "hc_show_sm_pane": True,
    "hc_show_eq": False,
    "hc_show_timer": False,
    "hc_show_price_line": True,
    "hc_bull_color": "#ffffff",
    "hc_bear_color": "#2e2e2e",
    "hc_cloud_bull_color": "#97d5ff",
    "hc_cloud_bear_color": "#f23645",
    "hc_sf_color": "#089981",
    "hc_ss_color": "#F23645",
    "hc_htf_color": "#000000",
    # Options-only
    "layout": "↔️ Split",
    "min_strike": "1000",
    "max_lot": "300",
    "chk_tv": True,
    "chk_tp": False,
    "chk_broker": False,
    "fo_chk_tv": True,
    "fo_chk_tp": False,
    "fo_chk_broker": False,
    "eq_chk_tv": True,
    "eq_chk_tp": False,
    "eq_chk_broker": False,
    "he_chk_tv": False,
    "he_chk_tp": False,
    "he_chk_broker": False,
}


def render_filter_sidebar(show_options_controls: bool = False, active_segment: str = "fo") -> Dict[str, Any]:
    """Docked right sidebar containing all JSTT Scanner v7.0 filters & columns."""
    is_he = active_segment == "he"
    if "js_filters" not in st.session_state:
        st.session_state["js_filters"] = dict(DEFAULT_FILTERS)
    if st.session_state.get("_hc_style_ver") != 3:
        _hc_defaults = {k: v for k, v in DEFAULT_FILTERS.items() if k.startswith("hc_")}
        st.session_state["js_filters"].update(_hc_defaults)
        for _k in list(st.session_state.keys()):
            if _k.startswith("jsw_hc_"):
                st.session_state.pop(_k, None)
        st.session_state["_hc_style_ver"] = 3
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
            if not is_he:
                layout_opts = ["↔️ Split", "📈 CE Max", "📉 PE Max"]
                layout_view = st.radio(
                    "Layout",
                    options=layout_opts,
                    index=layout_opts.index(sf["layout"]) if sf.get("layout") in layout_opts else 0,
                    key="jsw_layout",
                )
            else:
                layout_view = sf.get("layout", "↔️ Split")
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
                st.session_state["_he_scope_choice"] = "Selected Group"
                st.session_state["fo_scope_radio_grp"] = "Selected Group"
                st.session_state["spot_scope_radio_grp"] = "Selected Group"
                st.session_state["he_scope_radio_grp"] = "Selected Group"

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
        if not show_options_controls:
            lt1, lt2 = st.columns([1.25, 0.95], vertical_alignment="center")
            filter_ltp_on = lt1.checkbox("LTP Abv", value=bool(sf["filter_ltp_on"]), key="jsw_flt_ltp")
            _ltp_default = f"{float(sf['filter_ltp_val']):g}"
            _ltp_raw = lt2.text_input(
                "Min LTP", value=_ltp_default,
                label_visibility="collapsed", key="jsw_ltp_val_txt",
            ).strip()
            try:
                filter_ltp_val = float(_ltp_raw) if _ltp_raw else 0.0
            except ValueError:
                filter_ltp_val = float(sf["filter_ltp_val"])
        else:
            filter_ltp_on = bool(sf["filter_ltp_on"])
            filter_ltp_val = float(sf["filter_ltp_val"])
        if not is_he:
            c1, c2 = st.columns(2)
            scan_tf = c1.selectbox(
                "Scan TF",
                options=SCAN_TF_OPTIONS,
                index=SCAN_TF_OPTIONS.index(sf["scan_tf"]) if sf["scan_tf"] in SCAN_TF_OPTIONS else SCAN_TF_OPTIONS.index("15"),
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
            _csz_raw = b2.text_input(
                "Candle Size (%)",
                value=f"{float(sf['c_size_pct_val']):g}",
                help="Minimum candle body (%) to trigger BO column breakout.",
                key="jsw_bo_sz_txt",
            ).strip()
            try:
                c_size_pct_val = max(0.0, min(20.0, float(_csz_raw))) if _csz_raw else 0.0
            except ValueError:
                c_size_pct_val = float(sf["c_size_pct_val"])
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

            hl_meter = st.checkbox(
                "Meter Line Highlight (Purple b/w)",
                value=bool(sf["hl_meter"]),
                help="Highlight Meter Line cell in purple when value is between Lower and Upper.",
                key="jsw_hl_meter",
            )
            m1, m2 = st.columns(2)
            _m_low_raw = m1.text_input("Meter Min", value=f"{float(sf['meter_lower']):g}", key="jsw_m_low_txt").strip()
            _m_high_raw = m2.text_input("Meter Max", value=f"{float(sf['meter_upper']):g}", key="jsw_m_high_txt").strip()
            try:
                meter_lower = float(_m_low_raw) if _m_low_raw else 0.0
            except ValueError:
                meter_lower = float(sf["meter_lower"])
            try:
                meter_upper = float(_m_high_raw) if _m_high_raw else 100.0
            except ValueError:
                meter_upper = float(sf["meter_upper"])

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
            _ext1_raw = ex1.text_input("Abv", value=str(int(sf["filter_extremes1"])), key="jsw_ext1_txt").strip()
            _ext2_raw = ex2.text_input("Blw", value=str(int(sf["filter_extremes2"])), key="jsw_ext2_txt").strip()
            try:
                filter_extremes1 = max(0, min(100, int(float(_ext1_raw)))) if _ext1_raw else 80
            except ValueError:
                filter_extremes1 = int(sf["filter_extremes1"])
            try:
                filter_extremes2 = max(0, min(100, int(float(_ext2_raw)))) if _ext2_raw else 20
            except ValueError:
                filter_extremes2 = int(sf["filter_extremes2"])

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
        else:
            # HawkEye: show ONLY controls that actively apply to HawkEye; preserve all hidden settings untouched
            he_c1, he_c2 = st.columns(2)
            scan_tf = he_c1.selectbox(
                "Scan TF",
                options=SCAN_TF_OPTIONS,
                index=SCAN_TF_OPTIONS.index(sf["scan_tf"]) if sf["scan_tf"] in SCAN_TF_OPTIONS else SCAN_TF_OPTIONS.index("15"),
                key="jsw_he_tf",
            )
            _he_sort_opts = ["Percentage", "Alphabetical", "Price"]
            _cur_he_sort = str(sf.get("sort_by", "Percentage"))
            sort_by = he_c2.selectbox(
                "Sort By",
                options=_he_sort_opts,
                index=_he_sort_opts.index(_cur_he_sort) if _cur_he_sort in _he_sort_opts else 0,
                key="jsw_he_sort",
            )
            bo_period = sf.get("bo_period", "PD")
            c_size_pct_val = float(sf.get("c_size_pct_val", 0.33))
            back_days = int(sf.get("back_days", 0))
            htf_back_days = int(sf.get("htf_back_days", 0))
            cloud_filter = str(sf.get("cloud_filter", "All"))
            hl_meter = bool(sf.get("hl_meter", False))
            meter_lower = float(sf.get("meter_lower", 60.0))
            meter_upper = float(sf.get("meter_upper", 70.0))
            show_time_hl = bool(sf.get("show_time_hl", False))
            time_hl_lower = int(sf.get("time_hl_lower", 1430))
            time_hl_upper = int(sf.get("time_hl_upper", 1530))
            filter_extremes = bool(sf.get("filter_extremes", False))
            filter_extremes1 = int(sf.get("filter_extremes1", 80))
            filter_extremes2 = int(sf.get("filter_extremes2", 20))
            show_stock_tb = bool(sf.get("show_stock_tb", True))
            show_idx_tb = bool(sf.get("show_idx_tb", False))
            show_ltp = bool(sf.get("show_ltp", True))
            show_percent = bool(sf.get("show_percent", True))
            show_meter = bool(sf.get("show_meter", True))
            show_jstt = bool(sf.get("show_jstt", True))
            show_sm = bool(sf.get("show_sm", True))
            show_crossover = bool(sf.get("show_crossover", True))
            show_bo = bool(sf.get("show_bo", True))
            color_all_rows = bool(sf.get("color_all_rows", True))
            st.markdown("---")

        st.caption("Scrip Columns", help="Independent per tab (Options / Spot / HawkEye). TV: Tradingview Scrip · TP: Trade Point Scrip · Broker: Broker Scrip")
        seg_p = active_segment if active_segment in ("fo", "eq", "he") else "fo"
        _seg_def_tv = seg_p in ("fo", "eq")
        chk_tv = st.checkbox("TV", value=bool(sf.get(f"{seg_p}_chk_tv", _seg_def_tv)), key=f"jsw_{seg_p}_tv")
        chk_tp = st.checkbox("TP", value=bool(sf.get(f"{seg_p}_chk_tp", False)), key=f"jsw_{seg_p}_tp")
        chk_broker = st.checkbox("Broker", value=bool(sf.get(f"{seg_p}_chk_broker", False)), key=f"jsw_{seg_p}_broker")
        _fo_tv = chk_tv if seg_p == "fo" else bool(sf.get("fo_chk_tv", sf.get("chk_tv", True)))
        _fo_tp = chk_tp if seg_p == "fo" else bool(sf.get("fo_chk_tp", sf.get("chk_tp", False)))
        _fo_brk = chk_broker if seg_p == "fo" else bool(sf.get("fo_chk_broker", sf.get("chk_broker", False)))
        _eq_tv = chk_tv if seg_p == "eq" else bool(sf.get("eq_chk_tv", sf.get("chk_tv", True)))
        _eq_tp = chk_tp if seg_p == "eq" else bool(sf.get("eq_chk_tp", sf.get("chk_tp", False)))
        _eq_brk = chk_broker if seg_p == "eq" else bool(sf.get("eq_chk_broker", sf.get("chk_broker", False)))
        _he_tv = chk_tv if seg_p == "he" else bool(sf.get("he_chk_tv", False))
        _he_tp = chk_tp if seg_p == "he" else bool(sf.get("he_chk_tp", False))
        _he_brk = chk_broker if seg_p == "he" else bool(sf.get("he_chk_broker", False))

        with st.expander("Engine Settings (Pine Constants)", expanded=False):
            ep1, ep2 = st.columns(2)
            rsi_period = ep1.number_input("RSI Period", min_value=2, max_value=100, value=int(sf["rsi_period"]), key="jsw_rsi_p")
            ma_type = ep2.selectbox("Price MA", options=MA_TYPE_OPTIONS, index=MA_TYPE_OPTIONS.index(sf["ma_type"]), key="jsw_ma_t")
            mp1, mp2 = st.columns(2)
            ma_rsi_period = mp1.number_input("Meter MA Len", min_value=2, max_value=100, value=int(sf["ma_rsi_period"]), key="jsw_mrsi_p")
            ma_rsi_type = mp2.selectbox("Meter MA", options=MA_TYPE_OPTIONS, index=MA_TYPE_OPTIONS.index(sf["ma_rsi_type"]), key="jsw_mrsi_t")
            sm1, sm2 = st.columns(2)
            smma_fast_len = sm1.number_input("SMMA Fast", min_value=1, max_value=200, value=int(sf.get("smma_fast_len", SMMA_FAST_LEN)), key="jsw_smma_f")
            smma_slow_len = sm2.number_input("SMMA Slow", min_value=1, max_value=200, value=int(sf.get("smma_slow_len", SMMA_SLOW_LEN)), key="jsw_smma_s")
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

        with st.expander("Hover Chart Settings", expanded=False):
            hc_enabled = st.checkbox(
                "Enable Symbol Hover Chart",
                value=bool(sf.get("hc_enabled", True)),
                key="jsw_hc_on",
            )
            hc_bars = st.slider(
                "Candles Shown",
                min_value=15, max_value=120,
                value=max(15, min(120, int(sf.get("hc_bars", 60)))),
                step=5,
                key="jsw_hc_bars",
            )
            hc_cloud_opacity = st.slider(
                "SMMA Cloud Opacity (%)",
                min_value=0, max_value=85,
                value=int(sf.get("hc_cloud_opacity", 45)),
                step=5,
                key="jsw_hc_cop",
            )
            hc_width = st.slider(
                "Chart Width (px)",
                min_value=360, max_value=760,
                value=max(360, min(760, int(sf.get("hc_width", 560)))),
                step=10,
                key="jsw_hc_w",
            )
            htg1, htg2 = st.columns(2)
            hc_show_cloud = htg1.checkbox("Show Cloud", value=bool(sf.get("hc_show_cloud", True)), key="jsw_hc_cld")
            hc_show_sm_pane = htg2.checkbox("Show SM Pane", value=bool(sf.get("hc_show_sm_pane", True)), key="jsw_hc_smp")
            htg3, htg4 = st.columns(2)
            hc_show_htfsma = htg3.checkbox("Show HTFSMA", value=bool(sf.get("hc_show_htfsma", True)), key="jsw_hc_htf")
            hc_show_smma = htg4.checkbox("SMMA Edges", value=bool(sf.get("hc_show_smma", False)), key="jsw_hc_smma")
            htg5, htg6 = st.columns(2)
            hc_show_price_line = htg5.checkbox("Price Line", value=bool(sf.get("hc_show_price_line", True)), key="jsw_hc_pl")
            hc_show_eq = htg6.checkbox("Show EQ Line", value=bool(sf.get("hc_show_eq", False)), key="jsw_hc_eq")
            hc_show_timer = st.checkbox("Show Bar Timer", value=bool(sf.get("hc_show_timer", False)), key="jsw_hc_tmr")
            hcp1, hcp2 = st.columns(2)
            hc_bull_color = hcp1.color_picker("Up Candle", value=str(sf.get("hc_bull_color", "#ffffff")), key="jsw_hc_cbull")
            hc_bear_color = hcp2.color_picker("Down Candle", value=str(sf.get("hc_bear_color", "#2e2e2e")), key="jsw_hc_cbear")
            hcc1, hcc2 = st.columns(2)
            hc_cloud_bull_color = hcc1.color_picker("Cloud Bull", value=str(sf.get("hc_cloud_bull_color", "#97d5ff")), key="jsw_hc_ccldb")
            hc_cloud_bear_color = hcc2.color_picker("Cloud Bear", value=str(sf.get("hc_cloud_bear_color", "#f23645")), key="jsw_hc_ccldr")
            hcp3, hcp4 = st.columns(2)
            hc_sf_color = hcp3.color_picker("SMMA Fast", value=str(sf.get("hc_sf_color", "#089981")), key="jsw_hc_csf")
            hc_ss_color = hcp4.color_picker("SMMA Slow", value=str(sf.get("hc_ss_color", "#F23645")), key="jsw_hc_css")
            hc_htf_color = st.color_picker("HTFSMA Line", value=str(sf.get("hc_htf_color", "#000000")), key="jsw_hc_chtf")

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
            "smma_fast_len": int(smma_fast_len),
            "smma_slow_len": int(smma_slow_len),
            "hc_enabled": bool(hc_enabled),
            "hc_bars": int(hc_bars),
            "hc_width": int(hc_width),
            "hc_cloud_opacity": int(hc_cloud_opacity),
            "hc_show_cloud": bool(hc_show_cloud),
            "hc_show_smma": bool(hc_show_smma),
            "hc_show_htfsma": bool(hc_show_htfsma),
            "hc_show_sm_pane": bool(hc_show_sm_pane),
            "hc_show_eq": bool(hc_show_eq),
            "hc_show_timer": bool(hc_show_timer),
            "hc_show_price_line": bool(hc_show_price_line),
            "hc_bull_color": str(hc_bull_color),
            "hc_bear_color": str(hc_bear_color),
            "hc_cloud_bull_color": str(hc_cloud_bull_color),
            "hc_cloud_bear_color": str(hc_cloud_bear_color),
            "hc_sf_color": str(hc_sf_color),
            "hc_ss_color": str(hc_ss_color),
            "hc_htf_color": str(hc_htf_color),
            "layout": layout_view,
            "min_strike": min_strike,
            "max_lot": max_lot,
            "chk_tv": chk_tv,
            "chk_tp": chk_tp,
            "chk_broker": chk_broker,
            "fo_chk_tv": _fo_tv,
            "fo_chk_tp": _fo_tp,
            "fo_chk_broker": _fo_brk,
            "eq_chk_tv": _eq_tv,
            "eq_chk_tp": _eq_tp,
            "eq_chk_broker": _eq_brk,
            "he_chk_tv": _he_tv,
            "he_chk_tp": _he_tp,
            "he_chk_broker": _he_brk,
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

    _seg_p = "fo" if include_fo_cols else "eq"
    if sf.get(f"{_seg_p}_chk_tv", sf.get("chk_tv", True)) and "Tradingview Scrip" in df.columns:
        disp["Tradingview Scrip"] = df["Tradingview Scrip"]
    if sf.get(f"{_seg_p}_chk_tp", sf.get("chk_tp", False)) and "Trade Point Scrip" in df.columns:
        disp["Trade Point Scrip"] = df["Trade Point Scrip"]
    if sf.get(f"{_seg_p}_chk_broker", sf.get("chk_broker", False)) and "Broker Scrip" in df.columns:
        disp["Broker Scrip"] = df["Broker Scrip"]

    col_map = {"sm_col": sm_col, "cr_col": cr_col, "bo_col": bo_col}
    return disp, df, col_map


def _render_styled_table(
    title: str,
    df_raw: pd.DataFrame,
    sf: Dict[str, Any],
    key_prefix: str,
    include_fo_cols: bool = False,
    charts_map: Optional[Dict[str, Dict[str, Any]]] = None,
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
                pct_vals > 0, bg_green, np.where(pct_vals < 0, bg_red, ""),
            )

        if "METER LINE" in data.columns:
            mv = pd.to_numeric(meta_df["Meter"], errors="coerce").to_numpy(dtype=float)
            valid_mv = ~np.isnan(mv)
            in_band = valid_mv & hl_meter & (mv >= m_low) & (mv <= m_high)
            styles["METER LINE"] = np.where(in_band, bg_purple, "")

        if "JSTT CLOUD" in data.columns:
            c_dir = meta_df["cloud_dir"].to_numpy(dtype=int)
            styles["JSTT CLOUD"] = np.where(
                c_dir == 1, bg_green, np.where(c_dir == -1, bg_red, bg_gray)
            )

        if sm_col in data.columns:
            if fill_all:
                sm_state = meta_df["sm_state"].to_numpy(dtype=int)
                base_sm = np.where(
                    sm_state == 1, bg_green, np.where(sm_state == -1, bg_red, "")
                )
            else:
                sm_has = data[sm_col].astype(str).to_numpy() != ""
                sm_dir = meta_df["sm_dir"].to_numpy(dtype=int)
                base_sm = np.where(
                    sm_has & (sm_dir == 1), bg_green,
                    np.where(sm_has & (sm_dir == -1), bg_red, ""),
                )
            styles[sm_col] = np.where(is_rec, bg_yellow, base_sm)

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

    def _esc(val: Any) -> str:
        return html_lib.escape("" if val is None else str(val))

    t = THEME
    cols = list(disp.columns)
    num_cols = {c for c in ("StrikePrice", "Lot Size", "LTP", "% CHG", "METER LINE") if c in cols}
    style_df = _style_fn(disp)
    disp_records = disp.to_dict("records")
    style_records = style_df.to_dict("records")
    sr_indices = disp.index.tolist()

    def _fmt_cell(col: str, val: Any) -> str:
        if val is None or (isinstance(val, float) and np.isnan(val)):
            return "N/A" if col in ("LTP", "% CHG", "METER LINE") else ""
        if col in ("LTP", "METER LINE", "StrikePrice"):
            return f"{float(val):.2f}"
        if col == "% CHG":
            return f"{float(val):+.2f}%"
        if col == "Lot Size":
            return f"{int(val)}"
        return str(val)

    def _sort_val(col: str, val: Any) -> Any:
        if val is None or (isinstance(val, float) and np.isnan(val)):
            return ""
        if col in num_cols:
            return float(val)
        return str(val)

    thead_cells = ['<th data-col="0" data-type="num">Sr.</th>']
    for ci, col in enumerate(cols, start=1):
        dtype = "num" if col in num_cols else "str"
        align_cls = " col-sym" if col == "Symbol" else ""
        thead_cells.append(f'<th data-col="{ci}" data-type="{dtype}" class="{align_cls}">{_esc(col)}</th>')

    def _hex_to_rgba(hx: str, alpha: float) -> str:
        s = str(hx or "").strip().lstrip("#")
        if len(s) == 3:
            s = "".join(ch * 2 for ch in s)
        if len(s) != 6:
            return f"rgba(8, 153, 129, {alpha:.2f})"
        try:
            r, g, b = int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)
            return f"rgba({r}, {g}, {b}, {alpha:.2f})"
        except ValueError:
            return f"rgba(8, 153, 129, {alpha:.2f})"

    hc_enabled = bool(sf.get("hc_enabled", True))
    hc_bars_n = max(15, min(120, int(sf.get("hc_bars", 60))))
    hc_width_px = max(360, min(760, int(sf.get("hc_width", 560))))
    hc_cloud_alpha = max(0.0, min(0.85, float(sf.get("hc_cloud_opacity", 45)) / 100.0))
    hc_show_cloud = bool(sf.get("hc_show_cloud", True))
    hc_show_smma = bool(sf.get("hc_show_smma", False))
    hc_show_htfsma = bool(sf.get("hc_show_htfsma", True))
    hc_show_sm_pane = bool(sf.get("hc_show_sm_pane", True))
    hc_show_eq = bool(sf.get("hc_show_eq", False))
    hc_show_timer = bool(sf.get("hc_show_timer", False))
    hc_show_price_line = bool(sf.get("hc_show_price_line", True))

    body_rows: List[str] = []
    hover_charts: Dict[str, Dict[str, Any]] = {}
    meta_records = meta_df.to_dict("records")
    for sr_idx, row_vals, st_row, m_row in zip(sr_indices, disp_records, style_records, meta_records):
        ck = str(m_row.get("_chart_key", "") or m_row.get("Symbol", "") or "")
        if hc_enabled and charts_map and ck and ck in charts_map and charts_map[ck].get("bars"):
            c_raw = charts_map[ck]
            disp_sym = str(m_row.get("Symbol", ""))
            if include_fo_cols and m_row.get("OptionType") and m_row.get("StrikePrice") is not None:
                sp_v = float(m_row["StrikePrice"])
                sp_s = f"{int(sp_v)}" if sp_v.is_integer() else f"{sp_v:g}"
                disp_sym = f"{disp_sym} {sp_s} {m_row['OptionType']}"
            ltp_v = m_row.get("LTP", np.nan)
            pct_v = m_row.get("% CHG", np.nan)
            hover_charts[ck] = {
                "sym": disp_sym,
                "ltp": None if (ltp_v is None or (isinstance(ltp_v, float) and np.isnan(ltp_v))) else round(float(ltp_v), 2),
                "pct": None if (pct_v is None or (isinstance(pct_v, float) and np.isnan(pct_v))) else round(float(pct_v), 2),
                "sig": str(m_row.get("JSTT Cloud", "N/A")),
                "cdir": int(m_row.get("cloud_dir", 0) or 0),
                "tf": c_raw["tf"],
                "tf_s": c_raw["tf_s"],
                "htf": c_raw.get("htf", ""),
                "htf_len": c_raw.get("htf_len", 0),
                "sf_len": c_raw.get("sf_len", 11),
                "ss_len": c_raw.get("ss_len", 21),
                "bars": c_raw["bars"][-hc_bars_n:],
            }
        has_chart = ck in hover_charts

        tds = [f'<td class="td-sr" data-val="{sr_idx}">{sr_idx}</td>']
        for col in cols:
            raw_v = row_vals[col]
            txt = _esc(_fmt_cell(col, raw_v))
            st_css = st_row[col]
            sv = _esc(_sort_val(col, raw_v))
            style_attr = f' style="{st_css}"' if st_css else ""
            if col == "Symbol":
                cls_sym = "td-sym has-chart" if has_chart else "td-sym"
                ck_attr = f' data-ck="{_esc(ck)}"' if has_chart else ""
                inner = f'<span class="sym-hover">{txt}</span>' if has_chart else txt
                tds.append(f'<td class="{cls_sym}" data-val="{sv}"{ck_attr}{style_attr}>{inner}</td>')
            elif col == "Tradingview Scrip":
                tv_clean = str(raw_v or "").strip().rstrip(",").strip()
                tv_attr = f' data-tv="{_esc(tv_clean)}"' if tv_clean else ""
                tds.append(
                    f'<td class="td-tv" data-val="{sv}"{tv_attr} '
                    f'title="Right-click for TradingView options"{style_attr}>{txt}</td>'
                )
            elif col in num_cols:
                tds.append(f'<td class="td-num" data-val="{sv}"{style_attr}>{txt}</td>')
            else:
                tds.append(f'<td data-val="{sv}"{style_attr}>{txt}</td>')
        body_rows.append("<tr>" + "".join(tds) + "</tr>")

    is_dark = (THEME_MODE == "dark")
    hdr_bg = "#1e293b" if is_dark else "#f8fafc"
    row_hover = "rgba(148,163,184,0.12)" if is_dark else "rgba(15,23,42,0.04)"
    sel_bg = "rgba(56, 189, 248, 0.24)" if is_dark else "rgba(37, 99, 235, 0.16)"
    anchor_col = "#38bdf8" if is_dark else "#2563eb"
    toast_bg = "#0ea5e9" if is_dark else "#1d4ed8"
    min_tbl_h = (365 if hc_show_sm_pane else 310) if hover_charts else 240
    min_if_h = (405 if hc_show_sm_pane else 355) if hover_charts else 285
    tbl_max_h = min(760, max(min_tbl_h, 44 + len(disp) * 33))
    iframe_h = min(800, max(min_if_h, 52 + len(disp) * 33))
    charts_json = json.dumps(hover_charts, separators=(",", ":")).replace("</", "<\\/")

    # Hover chart palette faithful to chart look.txt (B&W candles + #97d5ff/#f23645 cloud + JSTT-SM pane)
    hc_bg = "#0f172a" if is_dark else "#ffffff"
    hc_hdr_bg = "#1e293b" if is_dark else "#f8fafc"
    hc_border = "#334155" if is_dark else "#cbd5e1"
    hc_grid = "rgba(148,163,184,0.18)" if is_dark else "rgba(15,23,42,0.07)"
    hc_axis = "#94a3b8" if is_dark else "#334155"
    raw_bull = str(sf.get("hc_bull_color", "#ffffff"))
    raw_bear = str(sf.get("hc_bear_color", "#2e2e2e"))
    hc_bull_body = "#0f172a" if (is_dark and raw_bull.lower() in ("#ffffff", "#fff")) else raw_bull
    hc_bear_body = "#e2e8f0" if (is_dark and raw_bear.lower() in ("#2e2e2e", "#000000", "#000")) else raw_bear
    hc_candle_edge = "#cbd5e1" if is_dark else "#374151"
    hc_eq_col = "#cbd5e1" if is_dark else "#000000"
    raw_htf_col = str(sf.get("hc_htf_color", "#000000"))
    hc_htf_col = "#f8fafc" if (is_dark and raw_htf_col.lower() in ("#000000", "#000")) else raw_htf_col
    hc_sf_col = str(sf.get("hc_sf_color", "#089981"))
    hc_ss_col = str(sf.get("hc_ss_color", "#F23645"))
    hc_cbull_hex = str(sf.get("hc_cloud_bull_color", "#97d5ff"))
    hc_cbear_hex = str(sf.get("hc_cloud_bear_color", "#f23645"))
    hc_cloud_bull = _hex_to_rgba(hc_cbull_hex, hc_cloud_alpha)
    hc_cloud_bear = _hex_to_rgba(hc_cbear_hex, max(0.0, hc_cloud_alpha - 0.06))

    html_doc = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<style>
  * {{ box-sizing: border-box; }}
  html, body {{
    margin: 0; padding: 0;
    background: transparent;
    color: {t['text']};
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    font-size: 13px;
  }}
  .wrap {{
    width: 100%;
    max-height: {tbl_max_h}px;
    overflow: auto;
    border: 1px solid {t['border']};
    border-radius: 10px;
    background: {t['surface']};
  }}
  table.jt {{ width: 100%; border-collapse: collapse; table-layout: auto; }}
  table.jt thead th {{
    position: sticky; top: 0; z-index: 5;
    background: {hdr_bg}; color: {t['text']};
    font-weight: 700; font-size: 12px;
    padding: 8px 10px;
    border-bottom: 1px solid {t['border']};
    border-right: 1px solid {t['border']};
    text-align: center; white-space: nowrap;
    cursor: pointer; user-select: none;
  }}
  table.jt thead th.col-sym {{ text-align: left; }}
  table.jt thead th:last-child, table.jt tbody td:last-child {{ border-right: none; }}
  table.jt tbody td {{
    padding: 5px 8px;
    border-bottom: 1px solid {t['border']};
    border-right: 1px solid {t['border']};
    text-align: center; font-weight: 600; font-size: 12.5px;
    white-space: nowrap; height: 31px;
    cursor: default; user-select: none; -webkit-user-select: none;
  }}
  table.jt tbody tr:last-child td {{ border-bottom: none; }}
  table.jt tbody tr:hover td {{ box-shadow: inset 0 0 0 9999px {row_hover}; }}
  table.jt tbody td.cell-sel {{ box-shadow: inset 0 0 0 9999px {sel_bg} !important; }}
  table.jt tbody td.cell-anchor {{ outline: 2px solid {anchor_col}; outline-offset: -2px; }}
  table.jt tbody td.td-sr {{ opacity: 0.6; font-size: 11.5px; width: 36px; font-variant-numeric: tabular-nums; }}
  table.jt tbody td.td-num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  table.jt tbody td.td-sym {{ text-align: left; }}
  table.jt tbody td.td-sym.has-chart {{ cursor: pointer; }}
  .sym-hover {{
    border-bottom: 1px dotted rgba(100,116,139,0.55);
    padding-bottom: 1px;
  }}
  table.jt tbody td.td-sym.has-chart:hover .sym-hover {{
    border-bottom-color: #089981;
  }}
  th.sort-asc::after {{ content: " ▲"; font-size: 10px; opacity: 0.7; }}
  th.sort-desc::after {{ content: " ▼"; font-size: 10px; opacity: 0.7; }}
  #copy-toast {{
    position: fixed; bottom: 12px; right: 14px; z-index: 10000; display: none;
    background: {toast_bg}; color: #fff; font-size: 11.5px; font-weight: 700;
    padding: 5px 10px; border-radius: 6px; box-shadow: 0 6px 18px rgba(0,0,0,0.22);
    pointer-events: none;
  }}
  #hc-tip {{
    position: fixed; z-index: 9999; display: none; pointer-events: none;
    width: min({hc_width_px}px, calc(100vw - 16px));
    background: {hc_bg}; color: {t['text']};
    border: 1px solid {hc_border}; border-radius: 10px;
    box-shadow: 0 14px 36px rgba(15, 23, 42, 0.24), 0 2px 6px rgba(15, 23, 42, 0.12);
    overflow: hidden;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  }}
  .hc-hdr {{
    display: flex; align-items: center; justify-content: space-between; gap: 6px;
    padding: 6px 10px; background: {hc_hdr_bg};
    border-bottom: 1px solid {hc_border};
    font-size: 11.5px;
  }}
  .hc-title {{ display: flex; align-items: center; gap: 6px; min-width: 0; }}
  .hc-sym {{ font-weight: 800; font-size: 12.5px; letter-spacing: 0.01em; white-space: nowrap; }}
  .hc-tf {{
    font-size: 10px; font-weight: 700; padding: 1px 6px; border-radius: 999px;
    background: rgba(59,130,246,0.14); color: {('#60a5fa' if is_dark else '#1d4ed8')};
    border: 1px solid rgba(59,130,246,0.28); white-space: nowrap;
  }}
  .hc-timer {{
    font-size: 10px; font-weight: 700; font-variant-numeric: tabular-nums;
    color: {hc_axis}; white-space: nowrap;
  }}
  .hc-right {{ display: flex; align-items: center; gap: 6px; white-space: nowrap; }}
  .hc-ltp {{ font-weight: 800; font-size: 12px; font-variant-numeric: tabular-nums; }}
  .hc-pct {{ font-weight: 700; font-size: 11px; font-variant-numeric: tabular-nums; }}
  .hc-sig {{
    font-size: 10px; font-weight: 800; padding: 1px 6px; border-radius: 5px;
    white-space: nowrap;
  }}
  .hc-leg {{
    display: flex; align-items: center; justify-content: space-between; gap: 6px;
    padding: 3px 10px; font-size: 10px; color: {hc_axis};
    border-bottom: 1px dashed {hc_grid}; flex-wrap: nowrap;
  }}
  .hc-leg-items {{ display: flex; align-items: center; gap: 8px; overflow: hidden; white-space: nowrap; }}
  .hc-dot {{ display: inline-block; width: 8px; height: 2.5px; border-radius: 2px; vertical-align: middle; margin-right: 3px; }}
  .hc-dot-eq {{ display: inline-block; width: 10px; height: 0; border-top: 1.5px dotted {hc_eq_col}; vertical-align: middle; margin-right: 3px; }}
  .hc-cloud-pill {{
    font-size: 9.5px; font-weight: 800; padding: 1px 6px; border-radius: 999px; white-space: nowrap;
  }}
  #hc-svg-box {{ padding: 2px 4px 4px 4px; }}
  #hc-svg-box svg {{ display: block; width: 100%; height: auto; }}
  table.jt tbody td.td-tv {{ cursor: context-menu; }}
  #tv-ctx-menu {{
    position: fixed;
    display: none;
    z-index: 10050;
    min-width: 196px;
    background: {hc_bg};
    color: {t['text']};
    border: 1px solid {t['border']};
    border-radius: 8px;
    box-shadow: {"0 14px 36px rgba(0,0,0,0.55)" if is_dark else "0 12px 32px rgba(15,23,42,0.18)"};
    padding: 5px;
    font-size: 12px;
  }}
  #tv-ctx-menu .ctx-hdr {{
    padding: 4px 8px 6px;
    margin-bottom: 3px;
    border-bottom: 1px solid {t['border']};
    font-weight: 800;
    font-size: 11px;
    opacity: 0.8;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }}
  #tv-ctx-menu a, #tv-ctx-menu button {{
    display: flex;
    align-items: center;
    gap: 7px;
    width: 100%;
    padding: 6px 8px;
    border: none;
    border-radius: 5px;
    background: transparent;
    color: {t['text']};
    text-decoration: none;
    font-family: inherit;
    font-size: 12px;
    font-weight: 600;
    text-align: left;
    cursor: pointer;
  }}
  #tv-ctx-menu a:hover, #tv-ctx-menu button:hover {{
    background: {"rgba(56,189,248,0.18)" if is_dark else "rgba(37,99,235,0.10)"};
  }}
</style>
</head>
<body>
<div class="wrap">
  <table class="jt" id="jtbl">
    <thead><tr>{"".join(thead_cells)}</tr></thead>
    <tbody>{"".join(body_rows)}</tbody>
  </table>
</div>
<div id="tv-ctx-menu"></div>
<div id="copy-toast"></div>
<div id="hc-tip">
  <div class="hc-hdr">
    <div class="hc-title">
      <span class="hc-sym" id="hc-sym"></span>
      <span class="hc-tf" id="hc-tf"></span>
      <span class="hc-timer" id="hc-timer"></span>
    </div>
    <div class="hc-right">
      <span class="hc-ltp" id="hc-ltp"></span>
      <span class="hc-pct" id="hc-pct"></span>
      <span class="hc-sig" id="hc-sig"></span>
    </div>
  </div>
  <div class="hc-leg">
    <div class="hc-leg-items" id="hc-leg-items"></div>
    <span class="hc-cloud-pill" id="hc-cloud-pill"></span>
  </div>
  <div id="hc-svg-box"></div>
</div>
<script>
(function() {{
  const tbl = document.getElementById("jtbl");
  const tbody = tbl.querySelector("tbody");
  const toast = document.getElementById("copy-toast");
  const CHARTS = {charts_json};
  const HC = {{
    grid: "{hc_grid}", axis: "{hc_axis}",
    bullBody: "{hc_bull_body}", bearBody: "{hc_bear_body}",
    edge: "{hc_candle_edge}", eq: "{hc_eq_col}", htf: "{hc_htf_col}",
    cBull: "{hc_cloud_bull}", cBear: "{hc_cloud_bear}",
    sf: "{hc_sf_col}", ss: "{hc_ss_col}",
    showCloud: {"true" if hc_show_cloud else "false"},
    showSmma: {"true" if hc_show_smma else "false"},
    showHtf: {"true" if hc_show_htfsma else "false"},
    showSmPane: {"true" if hc_show_sm_pane else "false"},
    showEq: {"true" if hc_show_eq else "false"},
    showTimer: {"true" if hc_show_timer else "false"},
    showPriceLine: {"true" if hc_show_price_line else "false"},
    dividerCol: "{hc_border}",
    width: {hc_width_px},
    bg: "{hc_bg}", dark: {"true" if is_dark else "false"}
  }};
  const tip = document.getElementById("hc-tip");
  const tipSym = document.getElementById("hc-sym");
  const tipTf = document.getElementById("hc-tf");
  const tipTimer = document.getElementById("hc-timer");
  const tipLtp = document.getElementById("hc-ltp");
  const tipPct = document.getElementById("hc-pct");
  const tipSig = document.getElementById("hc-sig");
  const tipLeg = document.getElementById("hc-leg-items");
  const tipCloudPill = document.getElementById("hc-cloud-pill");
  const tipSvgBox = document.getElementById("hc-svg-box");
  let activeCk = null, activeTd = null, timerInt = null;
  let anchorPos = null, focusPos = null, isDragging = false, toastTimer = null;

  function pad2(v) {{ return v < 10 ? "0" + v : "" + v; }}
  function fmtIst(ms, includeDate) {{
    const d = new Date(ms + 19800000);
    const hm = pad2(d.getUTCHours()) + ":" + pad2(d.getUTCMinutes());
    if (!includeDate) return hm;
    return d.getUTCDate() + "/" + (d.getUTCMonth() + 1) + " " + hm;
  }}
  function fmtPrice(v) {{
    if (v === null || v === undefined || isNaN(v)) return "—";
    const av = Math.abs(v);
    if (av >= 1000) return v.toFixed(1);
    return v.toFixed(2);
  }}
  function fmtRem(tfS) {{
    if (!tfS || tfS >= 86400) return "";
    const nowMs = Date.now();
    const ist = new Date(nowMs + 19800000);
    const dow = ist.getUTCDay();
    const mins = ist.getUTCHours() * 60 + ist.getUTCMinutes();
    if (dow === 0 || dow === 6 || mins < 555 || mins >= 930) return "";
    const sessionStartSec = 555 * 60;
    const nowSec = mins * 60 + ist.getUTCSeconds();
    const elapsed = Math.max(0, nowSec - sessionStartSec);
    const rem = tfS - (elapsed % tfS);
    const hh = Math.floor(rem / 3600);
    const mm = Math.floor((rem % 3600) / 60);
    const ss = Math.floor(rem % 60);
    return "(" + (tfS >= 3600 ? (pad2(hh) + ":" + pad2(mm) + ":" + pad2(ss)) : (pad2(mm) + ":" + pad2(ss))) + ")";
  }}
  function escXml(s) {{
    return String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
  }}
  function hideTip() {{
    tip.style.display = "none";
    activeCk = null; activeTd = null;
    if (timerInt) {{ clearInterval(timerInt); timerInt = null; }}
  }}
  function moveTip(x, y) {{
    const vw = window.innerWidth, vh = window.innerHeight;
    const cw = tip.offsetWidth || 468, ch = tip.offsetHeight || 286;
    let left = x + 16;
    let top = y + 14;
    if (left + cw > vw - 8) left = Math.max(8, x - cw - 14);
    if (left + cw > vw - 8) left = Math.max(8, vw - cw - 8);
    if (top + ch > vh - 8) top = Math.max(8, y - ch - 12);
    if (top + ch > vh - 8) top = Math.max(8, vh - ch - 8);
    if (top < 6) top = 6;
    tip.style.left = Math.round(left) + "px";
    tip.style.top = Math.round(top) + "px";
  }}
  function buildCloudPolys(bars, xAt, yAt) {{
    const out = [];
    for (let i = 0; i < bars.length - 1; i++) {{
      const f1 = bars[i][5], s1 = bars[i][6];
      const f2 = bars[i + 1][5], s2 = bars[i + 1][6];
      if (f1 === null || s1 === null || f2 === null || s2 === null) continue;
      const x1 = xAt(i), x2 = xAt(i + 1);
      const d1 = f1 - s1, d2 = f2 - s2;
      if ((d1 >= 0 && d2 >= 0) || (d1 <= 0 && d2 <= 0)) {{
        const col = (d1 + d2 >= 0) ? HC.cBull : HC.cBear;
        const pts = x1.toFixed(1)+","+yAt(f1).toFixed(1)+" "+x2.toFixed(1)+","+yAt(f2).toFixed(1)+" "+x2.toFixed(1)+","+yAt(s2).toFixed(1)+" "+x1.toFixed(1)+","+yAt(s1).toFixed(1);
        out.push('<polygon points="' + pts + '" fill="' + col + '"/>');
      }} else {{
        const t = d1 / (d1 - d2);
        const xc = x1 + t * (x2 - x1);
        const yc = yAt(f1 + t * (f2 - f1));
        const col1 = d1 >= 0 ? HC.cBull : HC.cBear;
        const col2 = d2 >= 0 ? HC.cBull : HC.cBear;
        out.push('<polygon points="'+x1.toFixed(1)+","+yAt(f1).toFixed(1)+" "+xc.toFixed(1)+","+yc.toFixed(1)+" "+x1.toFixed(1)+","+yAt(s1).toFixed(1)+'" fill="'+col1+'"/>');
        out.push('<polygon points="'+xc.toFixed(1)+","+yc.toFixed(1)+" "+x2.toFixed(1)+","+yAt(f2).toFixed(1)+" "+x2.toFixed(1)+","+yAt(s2).toFixed(1)+'" fill="'+col2+'"/>');
      }}
    }}
    return out.join("");
  }}
  function buildLinePath(bars, idx, xAt, yAt) {{
    let d = "", pen = false;
    for (let i = 0; i < bars.length; i++) {{
      const v = bars[i][idx];
      if (v === null || v === undefined || isNaN(v)) {{ pen = false; continue; }}
      d += (pen ? "L" : "M") + xAt(i).toFixed(1) + "," + yAt(v).toFixed(1);
      pen = true;
    }}
    return d;
  }}
  function resolvePills(pills, minY, maxY, gap) {{
    pills.sort(function(a, b) {{ return a.y - b.y; }});
    for (let i = 0; i < pills.length; i++) {{
      if (pills[i].y < minY) pills[i].y = minY;
      if (i > 0 && pills[i].y < pills[i - 1].y + gap) pills[i].y = pills[i - 1].y + gap;
    }}
    for (let i = pills.length - 1; i >= 0; i--) {{
      if (pills[i].y > maxY) pills[i].y = maxY;
      if (i < pills.length - 1 && pills[i].y > pills[i + 1].y - gap) pills[i].y = pills[i + 1].y - gap;
    }}
    return pills;
  }}
  function renderChart(data) {{
    const bars = data.bars || [];
    if (!bars.length) return;
    tipSym.textContent = data.sym || "";
    tipTf.textContent = data.tf || "";
    tipTimer.textContent = "";
    const last = bars[bars.length - 1];
    tipLtp.textContent = data.ltp !== null ? fmtPrice(data.ltp) : fmtPrice(last[4]);
    const pct = data.pct;
    if (pct !== null && pct !== undefined) {{
      tipPct.textContent = (pct >= 0 ? "+" : "") + pct.toFixed(2) + "%";
      tipPct.style.color = pct > 0 ? (HC.dark ? "#34d399" : "#059669") : (pct < 0 ? (HC.dark ? "#fb7185" : "#dc2626") : HC.axis);
    }} else tipPct.textContent = "";
    const sig = data.sig || "N/A";
    tipSig.textContent = sig;
    if (sig === "Up") {{ tipSig.style.background = "rgba(8,153,129,0.20)"; tipSig.style.color = HC.dark ? "#34d399" : "#047857"; }}
    else if (sig === "Down") {{ tipSig.style.background = "rgba(242,54,69,0.20)"; tipSig.style.color = HC.dark ? "#fb7185" : "#b91c1c"; }}
    else if (sig === "Zone") {{ tipSig.style.background = "rgba(59,130,246,0.18)"; tipSig.style.color = HC.dark ? "#60a5fa" : "#1d4ed8"; }}
    else {{ tipSig.style.background = "rgba(148,163,184,0.20)"; tipSig.style.color = HC.axis; }}

    const sfV = last[5], ssV = last[6], htV = last[7];
    const sfLbl = "SMMA " + (data.sf_len || 11);
    const ssLbl = "SMMA " + (data.ss_len || 21);
    const htLbl = "HTF" + (data.htf ? " " + data.htf : "");
    const legParts = [];
    if (HC.showSmma || HC.showCloud) {{
      legParts.push('<span><i class="hc-dot" style="background:' + HC.sf + '"></i>' + escXml(sfLbl) + ' <b>' + fmtPrice(sfV) + '</b></span>');
      legParts.push('<span><i class="hc-dot" style="background:' + HC.ss + '"></i>' + escXml(ssLbl) + ' <b>' + fmtPrice(ssV) + '</b></span>');
    }}
    if (HC.showHtf) {{
      legParts.push('<span><i class="hc-dot" style="background:' + HC.htf + '"></i>' + escXml(htLbl) + ' <b>' + fmtPrice(htV) + '</b></span>');
    }}
    if (HC.showEq) legParts.push('<span><i class="hc-dot-eq"></i>EQ</span>');
    tipLeg.innerHTML = legParts.join("");

    if (sfV !== null && ssV !== null) {{
      const isBullCloud = sfV >= ssV;
      tipCloudPill.textContent = isBullCloud ? "▲ Bull Cloud" : "▼ Bear Cloud";
      tipCloudPill.style.background = isBullCloud ? HC.cBull : HC.cBear;
      tipCloudPill.style.color = isBullCloud ? (HC.dark ? "#e0f2fe" : "#0369a1") : (HC.dark ? "#ffe4e6" : "#991b1b");
    }} else {{
      tipCloudPill.textContent = "Cloud N/A";
      tipCloudPill.style.background = "rgba(148,163,184,0.18)";
      tipCloudPill.style.color = HC.axis;
    }}

    const hasSmData = HC.showSmPane && bars.some(function(b) {{ return (b[8] !== null && b[8] !== undefined) || (b[9] !== null && b[9] !== undefined); }});
    const W = HC.width || 560;
    const pL = 6, pR = 60, pT = HC.showTimer ? 28 : 10;
    const priceH = hasSmData ? 202 : 210;
    const smTop = pT + priceH + 8;
    const smH = hasSmData ? 78 : 0;
    const xAxisH = 19;
    const H = hasSmData ? (smTop + smH + xAxisH) : (pT + priceH + xAxisH);
    const pw = W - pL - pR;
    const priceBot = pT + priceH;

    let yMin = Infinity, yMax = -Infinity;
    let hiVal = -Infinity, loVal = Infinity;
    for (let i = 0; i < bars.length; i++) {{
      const b = bars[i];
      if (b[2] > hiVal) hiVal = b[2];
      if (b[3] < loVal) loVal = b[3];
      if (b[2] > yMax) yMax = b[2];
      if (b[3] < yMin) yMin = b[3];
      for (let k = 5; k <= 7; k++) {{
        if ((k === 7 && !HC.showHtf) || ((k === 5 || k === 6) && !HC.showSmma && !HC.showCloud)) continue;
        if (b[k] !== null && b[k] !== undefined && !isNaN(b[k])) {{
          if (b[k] > yMax) yMax = b[k];
          if (b[k] < yMin) yMin = b[k];
        }}
      }}
    }}
    if (!isFinite(yMin) || !isFinite(yMax)) return;
    if (yMax <= yMin) {{ yMax += 1; yMin -= 1; }}
    const pad = (yMax - yMin) * 0.09;
    yMin -= pad; yMax += pad;
    const ySpan = yMax - yMin;

    const n = bars.length;
    const slotW = pw / Math.max(1, n);
    const bodyW = Math.max(2.2, Math.min(18.0, slotW * 0.64));
    const xAt = function(i) {{ return pL + (i + 0.5) * slotW; }};
    const yAt = function(v) {{ return pT + (1 - (v - yMin) / ySpan) * priceH; }};

    const parts = [];

    // Day boundaries (vertical dotted session lines ONLY on 15m and 30m timeframes)
    const showSessionLines = (data.tf_s === 900 || data.tf_s === 1800);
    const dayStarts = [];
    let prevDayKey = null;
    for (let i = 0; i < n; i++) {{
      const d = new Date(bars[i][0] + 19800000);
      const dk = d.getUTCFullYear() + "-" + d.getUTCMonth() + "-" + d.getUTCDate();
      if (prevDayKey !== null && dk !== prevDayKey) {{
        dayStarts.push({{ idx: i, day: String(d.getUTCDate()) }});
        if (showSessionLines) {{
          const sx = (xAt(i) - slotW * 0.5).toFixed(1);
          parts.push('<line x1="'+sx+'" y1="'+pT+'" x2="'+sx+'" y2="'+(H-xAxisH)+'" stroke="'+(HC.dark?"rgba(148,163,184,0.28)":"rgba(100,116,139,0.42)")+'" stroke-width="0.9" stroke-dasharray="1.5,2.5"/>');
        }}
      }} else if (prevDayKey === null) {{
        dayStarts.push({{ idx: i, day: String(d.getUTCDate()), first: true }});
      }}
      prevDayKey = dk;
    }}

    // Price pane horizontal gridlines & right Y-axis labels
    const ticks = 4;
    for (let ti = 0; ti <= ticks; ti++) {{
      const val = yMin + (ti / ticks) * ySpan;
      const yy = yAt(val).toFixed(1);
      parts.push('<line x1="'+pL+'" y1="'+yy+'" x2="'+(W-pR)+'" y2="'+yy+'" stroke="'+HC.grid+'" stroke-width="0.9"/>');
      parts.push('<text x="'+(W-pR+5)+'" y="'+(parseFloat(yy)+3.2).toFixed(1)+'" fill="'+HC.axis+'" font-size="9" font-variant-numeric="tabular-nums">'+fmtPrice(val)+'</text>');
    }}

    // 1. Silky SMMA 11/21 Cloud (#97d5ff bull / #f23645 bear from chart look.txt)
    if (HC.showCloud) parts.push(buildCloudPolys(bars, xAt, yAt));

    // 2. Optional centered TF + bar timer label
    if (HC.showTimer) {{
      const cxBlock = ((xAt(0) + xAt(n - 1)) / 2.0).toFixed(1);
      const infoCol = HC.dark ? "#e2e8f0" : "#1a1a1a";
      const remTxt = fmtRem(data.tf_s) || "(00:00:00)";
      parts.push('<text id="hc-blk-tf" x="'+cxBlock+'" y="11" fill="'+infoCol+'" font-size="10.5" font-weight="700" text-anchor="middle">'+escXml(data.tf || "")+'</text>');
      parts.push('<text id="hc-blk-rem" x="'+cxBlock+'" y="22" fill="'+infoCol+'" font-size="9.5" font-weight="600" text-anchor="middle" font-variant-numeric="tabular-nums">'+escXml(remTxt)+'</text>');
    }}

    // 3. Optional HTFSMA dotted line (exact chart look.txt: style = "Dotted")
    if (HC.showHtf) {{
      const htPath = buildLinePath(bars, 7, xAt, yAt);
      if (htPath) {{
        parts.push('<path d="'+htPath+'" fill="none" stroke="'+HC.htf+'" stroke-width="1.15" stroke-dasharray="1.5,2.2" stroke-linejoin="round"/>');
      }}
    }}

    // 4. Black & White Candlesticks (Up = white fill w/ dark border, Down = black/dark fill)
    for (let i = 0; i < n; i++) {{
      const b = bars[i];
      const o = b[1], h = b[2], l = b[3], c = b[4];
      const bull = c >= o;
      const cx = xAt(i);
      const yH = yAt(h), yL = yAt(l);
      const yTop = yAt(Math.max(o, c)), yBot = yAt(Math.min(o, c));
      const bh = Math.max(1.2, yBot - yTop);
      parts.push('<line x1="'+cx.toFixed(1)+'" y1="'+yH.toFixed(1)+'" x2="'+cx.toFixed(1)+'" y2="'+yL.toFixed(1)+'" stroke="'+HC.edge+'" stroke-width="0.95"/>');
      parts.push('<rect x="'+(cx-bodyW/2).toFixed(1)+'" y="'+yTop.toFixed(1)+'" width="'+bodyW.toFixed(1)+'" height="'+bh.toFixed(1)+'" fill="'+(bull?HC.bullBody:HC.bearBody)+'" stroke="'+HC.edge+'" stroke-width="0.85"/>');
    }}

    // 5. Optional Horizontal step-dotted Equilibrium line
    if (HC.showEq && n > 1) {{
      for (let i = 0; i < n - 1; i++) {{
        const eqY = yAt((bars[i][2] + bars[i][3]) / 2.0).toFixed(1);
        const x1 = (xAt(i) + bodyW / 2.0).toFixed(1);
        const x2 = (xAt(i + 1) - bodyW / 2.0).toFixed(1);
        if (parseFloat(x2) > parseFloat(x1)) {{
          parts.push('<line x1="'+x1+'" y1="'+eqY+'" x2="'+x2+'" y2="'+eqY+'" stroke="'+HC.eq+'" stroke-width="1.1" stroke-dasharray="1.3,2.2"/>');
        }}
      }}
    }}

    // 6. Optional dotted SMMA Fast/Slow edges (chart look.txt style = "Dotted")
    if (HC.showSmma) {{
      const sfPath = buildLinePath(bars, 5, xAt, yAt);
      const ssPath = buildLinePath(bars, 6, xAt, yAt);
      if (sfPath) parts.push('<path d="'+sfPath+'" fill="none" stroke="'+HC.sf+'" stroke-width="1.15" stroke-dasharray="1.4,2.2"/>');
      if (ssPath) parts.push('<path d="'+ssPath+'" fill="none" stroke="'+HC.ss+'" stroke-width="1.15" stroke-dasharray="1.4,2.2"/>');
    }}

    // 7. Dotted High / Low / LTP reference lines & crisp right-axis pills (TradingView layout)
    const lc = last[4];
    const hiY = yAt(hiVal), loY = yAt(loVal), ly = yAt(lc);
    if (isFinite(hiVal)) parts.push('<line x1="'+pL+'" y1="'+hiY.toFixed(1)+'" x2="'+(W-pR)+'" y2="'+hiY.toFixed(1)+'" stroke="rgba(148,163,184,0.45)" stroke-width="0.7" stroke-dasharray="1.5,2.5"/>');
    if (isFinite(loVal)) parts.push('<line x1="'+pL+'" y1="'+loY.toFixed(1)+'" x2="'+(W-pR)+'" y2="'+loY.toFixed(1)+'" stroke="rgba(148,163,184,0.45)" stroke-width="0.7" stroke-dasharray="1.5,2.5"/>');
    if (HC.showPriceLine) {{
      parts.push('<line x1="'+pL+'" y1="'+ly.toFixed(1)+'" x2="'+(W-pR)+'" y2="'+ly.toFixed(1)+'" stroke="'+(HC.dark?"#f8fafc":"#111827")+'" stroke-width="0.9" stroke-dasharray="1.5,2"/>');
    }}

    const rPills = [];
    if (isFinite(hiVal)) rPills.push({{ y: hiY, txt: fmtPrice(hiVal), bg: HC.dark?"#1e3a5f":"#dbeafe", fg: HC.dark?"#bfdbfe":"#1e3a8a", lbl: "High" }});
    if (isFinite(loVal)) rPills.push({{ y: loY, txt: fmtPrice(loVal), bg: HC.dark?"#1e3a5f":"#dbeafe", fg: HC.dark?"#bfdbfe":"#1e3a8a", lbl: "Low" }});
    if (HC.showHtf && htV !== null && htV !== undefined && !isNaN(htV)) rPills.push({{ y: yAt(htV), txt: fmtPrice(htV), bg: "#334155", fg: "#ffffff" }});
    if ((HC.showSmma || HC.showCloud) && ssV !== null && ssV !== undefined && !isNaN(ssV)) rPills.push({{ y: yAt(ssV), txt: fmtPrice(ssV), bg: HC.ss, fg: "#ffffff" }});
    if ((HC.showSmma || HC.showCloud) && sfV !== null && sfV !== undefined && !isNaN(sfV)) rPills.push({{ y: yAt(sfV), txt: fmtPrice(sfV), bg: HC.sf, fg: "#ffffff" }});
    if (HC.showPriceLine) rPills.push({{ y: ly, txt: fmtPrice(lc), bg: HC.dark?"#f8fafc":"#000000", fg: HC.dark?"#0f172a":"#ffffff", top: true }});
    resolvePills(rPills, pT + 6, priceBot - 6, 12.5);
    // Draw non-top pills first, then LTP black pill on top
    rPills.forEach(function(pl) {{
      if (pl.lbl) {{
        parts.push('<rect x="'+(W-pR-24)+'" y="'+(pl.y-5.8).toFixed(1)+'" width="23" height="11.6" rx="2" fill="'+pl.bg+'"/>');
        parts.push('<text x="'+(W-pR-12.5)+'" y="'+(pl.y+3.0).toFixed(1)+'" fill="'+pl.fg+'" font-size="7.5" font-weight="700" text-anchor="middle">'+pl.lbl+'</text>');
      }}
      parts.push('<rect x="'+(W-pR+1)+'" y="'+(pl.y-6.2).toFixed(1)+'" width="'+(pR-3)+'" height="12.4" rx="2.5" fill="'+pl.bg+'"/>');
      parts.push('<text x="'+(W-pR+4.5)+'" y="'+(pl.y+3.1).toFixed(1)+'" fill="'+pl.fg+'" font-size="8.6" font-weight="700" font-variant-numeric="tabular-nums">'+pl.txt+'</text>');
    }});

    // 8. Bottom Pane: JSTT-SM Oscillator (exact port of chart look.txt!)
    if (hasSmData) {{
      const smBot = smTop + smH;
      // Crisp divider line between price pane and SM pane
      parts.push('<line x1="0" y1="'+(priceBot+4)+'" x2="'+W+'" y2="'+(priceBot+4)+'" stroke="'+HC.dividerCol+'" stroke-width="1"/>');

      let smMin = 15, smMax = 85;
      for (let i = 0; i < n; i++) {{
        const sv = bars[i][8], mv = bars[i][9];
        if (sv !== null && sv !== undefined && !isNaN(sv)) {{ if (sv < smMin) smMin = sv; if (sv > smMax) smMax = sv; }}
        if (mv !== null && mv !== undefined && !isNaN(mv)) {{ if (mv < smMin) smMin = mv; if (mv > smMax) smMax = mv; }}
      }}
      smMin = Math.max(0, Math.floor(smMin - 4));
      smMax = Math.min(100, Math.ceil(smMax + 4));
      const smSpan = Math.max(10, smMax - smMin);
      const ySm = function(v) {{ return smTop + 4 + (1 - (v - smMin) / smSpan) * (smH - 8); }};

      // Alternating green/red regime background shading (trend = Strength vs Meter)
      let bgState = 0;
      let segStart = 0;
      const smBgBull = HC.dark ? "rgba(16,185,129,0.12)" : "rgba(34,197,94,0.09)";
      const smBgBear = HC.dark ? "rgba(244,63,94,0.12)" : "rgba(239,68,68,0.09)";
      for (let i = 0; i < n; i++) {{
        const sv = bars[i][8], mv = bars[i][9];
        let nextState = bgState;
        if (i > 0 && sv !== null && mv !== null && bars[i-1][8] !== null && bars[i-1][9] !== null) {{
          if (sv > mv && bars[i-1][8] <= bars[i-1][9]) nextState = 1;
          else if (sv < mv && bars[i-1][8] >= bars[i-1][9]) nextState = -1;
        }} else if (bgState === 0 && sv !== null && mv !== null) {{
          nextState = sv >= mv ? 1 : -1;
        }}
        if (nextState !== bgState && bgState !== 0) {{
          const bx1 = Math.max(pL, xAt(segStart) - slotW * 0.5);
          const bx2 = xAt(i) - slotW * 0.5;
          parts.push('<rect x="'+bx1.toFixed(1)+'" y="'+smTop+'" width="'+Math.max(1, bx2-bx1).toFixed(1)+'" height="'+smH+'" fill="'+(bgState===1?smBgBull:smBgBear)+'"/>');
          segStart = i;
        }}
        bgState = nextState;
      }}
      if (bgState !== 0) {{
        const bx1 = Math.max(pL, xAt(segStart) - slotW * 0.5);
        const bx2 = W - pR;
        parts.push('<rect x="'+bx1.toFixed(1)+'" y="'+smTop+'" width="'+Math.max(1, bx2-bx1).toFixed(1)+'" height="'+smH+'" fill="'+(bgState===1?smBgBull:smBgBear)+'"/>');
      }}

      // Horizontal dashed levels: 80 (red), 50 (gray), 20 (green)
      [{{v:80,c:"#ef4444"}},{{v:50,c:"#64748b"}},{{v:20,c:"#22c55e"}}].forEach(function(lv) {{
        if (lv.v < smMin || lv.v > smMax) return;
        const ly2 = ySm(lv.v).toFixed(1);
        parts.push('<line x1="'+pL+'" y1="'+ly2+'" x2="'+(W-pR)+'" y2="'+ly2+'" stroke="'+lv.c+'" stroke-width="0.9" stroke-dasharray="3,3" opacity="0.85"/>');
        parts.push('<text x="'+(W-pR+5)+'" y="'+(parseFloat(ly2)+3).toFixed(1)+'" fill="'+HC.axis+'" font-size="8.2" font-variant-numeric="tabular-nums">'+lv.v+'</text>');
      }});

      // Strength (blue #2962ff) and Meter (purple #9c27b0) lines
      const strPath = buildLinePath(bars, 8, xAt, ySm);
      const mtrPath = buildLinePath(bars, 9, xAt, ySm);
      if (strPath) parts.push('<path d="'+strPath+'" fill="none" stroke="#2962ff" stroke-width="1.25" stroke-linejoin="round"/>');
      if (mtrPath) parts.push('<path d="'+mtrPath+'" fill="none" stroke="#9c27b0" stroke-width="1.25" stroke-linejoin="round"/>');

      // Top-left JSTT-SM readout
      const lStr = last[8], lMtr = last[9];
      parts.push(
        '<text x="'+(pL+4)+'" y="'+(smTop+11)+'" font-size="8.8" font-weight="700" fill="'+HC.axis+'">JSTT-SM  ' +
        '<tspan fill="#2962ff">'+(lStr!==null&&lStr!==undefined?lStr.toFixed(2):"—")+'</tspan>  ' +
        '<tspan fill="#9c27b0">'+(lMtr!==null&&lMtr!==undefined?lMtr.toFixed(2):"—")+'</tspan></text>'
      );

      // Right-axis pills for Strength (blue) & Meter (purple)
      const smPills = [];
      if (lStr !== null && lStr !== undefined && !isNaN(lStr)) smPills.push({{ y: ySm(lStr), txt: lStr.toFixed(2), bg: "#2962ff", fg: "#ffffff" }});
      if (lMtr !== null && lMtr !== undefined && !isNaN(lMtr)) smPills.push({{ y: ySm(lMtr), txt: lMtr.toFixed(2), bg: "#9c27b0", fg: "#ffffff" }});
      resolvePills(smPills, smTop + 7, smBot - 7, 12.2);
      smPills.forEach(function(pl) {{
        parts.push('<rect x="'+(W-pR+1)+'" y="'+(pl.y-5.8).toFixed(1)+'" width="'+(pR-3)+'" height="11.6" rx="2.5" fill="'+pl.bg+'"/>');
        parts.push('<text x="'+(W-pR+4.5)+'" y="'+(pl.y+3.0).toFixed(1)+'" fill="'+pl.fg+'" font-size="8.4" font-weight="700" font-variant-numeric="tabular-nums">'+pl.txt+'</text>');
      }});
    }}

    // 9. Shared X-axis labels (day numbers at day boundaries + mid-day times, just like TradingView)
    const multiDay = dayStarts.length > 1;
    if (multiDay) {{
      let lastXLabel = -999;
      dayStarts.forEach(function(ds) {{
        const xx = xAt(ds.idx);
        if (xx - lastXLabel < 26) return;
        parts.push('<text x="'+xx.toFixed(1)+'" y="'+(H-5)+'" fill="'+HC.axis+'" font-size="9" font-weight="700" text-anchor="middle">'+ds.day+'</text>');
        lastXLabel = xx;
      }});
      // Subtle 12:00 labels where space permits
      for (let i = 0; i < n; i++) {{
        const d = new Date(bars[i][0] + 19800000);
        if (d.getUTCHours() === 12 && d.getUTCMinutes() === 0) {{
          const xx = xAt(i);
          let clash = false;
          for (let j = 0; j < dayStarts.length; j++) {{
            if (Math.abs(xAt(dayStarts[j].idx) - xx) < 30) {{ clash = true; break; }}
          }}
          if (!clash) {{
            parts.push('<text x="'+xx.toFixed(1)+'" y="'+(H-5)+'" fill="'+HC.axis+'" font-size="8.5" text-anchor="middle" opacity="0.8">12:00</text>');
          }}
        }}
      }}
    }} else {{
      const step = Math.max(1, Math.floor((n - 1) / 4));
      for (let xi = 0; xi < n; xi += step) {{
        const anchor = xi === 0 ? "start" : (xi >= n - 1 ? "end" : "middle");
        parts.push('<text x="'+xAt(xi).toFixed(1)+'" y="'+(H-5)+'" fill="'+HC.axis+'" font-size="8.8" text-anchor="'+anchor+'" font-variant-numeric="tabular-nums">'+fmtIst(bars[xi][0], false)+'</text>');
      }}
    }}

    // Right axis vertical border line
    parts.push('<line x1="'+(W-pR)+'" y1="0" x2="'+(W-pR)+'" y2="'+(H-xAxisH)+'" stroke="'+HC.dividerCol+'" stroke-width="0.9"/>');
    parts.push('<line x1="0" y1="'+(H-xAxisH)+'" x2="'+W+'" y2="'+(H-xAxisH)+'" stroke="'+HC.dividerCol+'" stroke-width="0.9"/>');

    tipSvgBox.innerHTML = '<svg viewBox="0 0 '+W+' '+H+'" xmlns="http://www.w3.org/2000/svg">' + parts.join("") + '</svg>';
  }}
  function showTipForTd(td, x, y) {{
    const ck = td.getAttribute("data-ck");
    if (!ck || !CHARTS[ck] || isDragging) return;
    if (activeCk !== ck) {{
      activeCk = ck; activeTd = td;
      renderChart(CHARTS[ck]);
      tip.style.display = "block";
      if (timerInt) clearInterval(timerInt);
      timerInt = setInterval(function() {{
        if (!activeCk || !CHARTS[activeCk]) return;
        const rem = fmtRem(CHARTS[activeCk].tf_s) || "(00:00:00)";
        tipTimer.textContent = "";
        const blkRem = document.getElementById("hc-blk-rem");
        if (blkRem) blkRem.textContent = rem;
      }}, 1000);
    }}
    moveTip(x, y);
  }}
  tbody.addEventListener("mouseover", function(e) {{
    const td = e.target.closest("td.td-sym.has-chart");
    if (!td) return;
    showTipForTd(td, e.clientX, e.clientY);
  }});
  tbody.addEventListener("mousemove", function(e) {{
    const td = e.target.closest("td.td-sym.has-chart");
    if (!td) {{ if (activeCk) hideTip(); return; }}
    if (tip.style.display === "block" && activeCk === td.getAttribute("data-ck")) moveTip(e.clientX, e.clientY);
    else showTipForTd(td, e.clientX, e.clientY);
  }});
  tbody.addEventListener("mouseout", function(e) {{
    const td = e.target.closest("td.td-sym.has-chart");
    if (!td) return;
    if (!td.contains(e.relatedTarget)) hideTip();
  }});
  const wrapEl = document.querySelector(".wrap");
  if (wrapEl) wrapEl.addEventListener("scroll", function() {{ hideTip(); hideCtxMenu(); }}, {{ passive: true }});

  const SCAN_TF = {json.dumps(str(sf.get("scan_tf", "15")))};
  const ctxMenu = document.getElementById("tv-ctx-menu");
  function hideCtxMenu() {{
    if (ctxMenu) ctxMenu.style.display = "none";
  }}
  function openTvCtxMenu(tvRaw, x, y) {{
    const sym = String(tvRaw || "").trim().replace(/,+$/, "").trim();
    if (!sym || !ctxMenu) return;
    hideTip();
    const chartUrl = "https://in.tradingview.com/chart/?symbol=" + encodeURIComponent(sym) + "&interval=" + encodeURIComponent(SCAN_TF);
    ctxMenu.innerHTML =
      '<div class="ctx-hdr">' + escXml(sym) + '</div>' +
      '<a href="' + chartUrl + '" target="_blank" rel="noopener noreferrer" data-ctx-close="1">📈 Open Chart (' + escXml(SCAN_TF) + ')</a>' +
      '<button type="button" data-ctx-copy="' + escXml(sym) + '">📋 Copy Ticker</button>';
    ctxMenu.style.display = "block";
    const mw = ctxMenu.offsetWidth || 205;
    const mh = ctxMenu.offsetHeight || 115;
    const vw = window.innerWidth;
    const vh = window.innerHeight;
    let left = x + 4;
    let top = y + 4;
    if (left + mw > vw - 6) left = Math.max(6, x - mw - 4);
    if (top + mh > vh - 6) top = Math.max(6, y - mh - 4);
    ctxMenu.style.left = Math.round(left) + "px";
    ctxMenu.style.top = Math.round(top) + "px";
  }}
  tbody.addEventListener("contextmenu", function(e) {{
    const td = e.target.closest("td.td-tv");
    if (!td) return;
    const tvSym = td.getAttribute("data-tv") || td.textContent;
    if (!tvSym || tvSym.trim() === "—" || tvSym.trim() === "N/A") return;
    e.preventDefault();
    e.stopPropagation();
    openTvCtxMenu(tvSym, e.clientX, e.clientY);
  }});
  if (ctxMenu) {{
    ctxMenu.addEventListener("click", function(e) {{
      const copyBtn = e.target.closest("[data-ctx-copy]");
      if (copyBtn) {{
        const txt = copyBtn.getAttribute("data-ctx-copy") || "";
        const ta = document.createElement("textarea");
        ta.value = txt;
        ta.style.position = "fixed";
        ta.style.opacity = "0";
        document.body.appendChild(ta);
        ta.focus();
        ta.select();
        try {{ document.execCommand("copy"); showToast("Copied " + txt); }} catch (_) {{}}
        document.body.removeChild(ta);
        hideCtxMenu();
        return;
      }}
      if (e.target.closest("[data-ctx-close]")) {{
        setTimeout(hideCtxMenu, 30);
      }}
    }});
  }}
  document.addEventListener("mousedown", function(e) {{
    if (ctxMenu && !ctxMenu.contains(e.target)) hideCtxMenu();
  }});

  function showToast(msg) {{
    toast.textContent = msg;
    toast.style.display = "block";
    if (toastTimer) clearTimeout(toastTimer);
    toastTimer = setTimeout(function() {{ toast.style.display = "none"; }}, 1200);
  }}
  function getCellPos(td) {{
    if (!td || !td.parentElement) return null;
    const rows = Array.from(tbody.querySelectorAll("tr"));
    const r = rows.indexOf(td.parentElement), c = td.cellIndex;
    return (r < 0 || c < 0) ? null : {{ r: r, c: c }};
  }}
  function clearSelection() {{
    tbody.querySelectorAll("td.cell-sel, td.cell-anchor").forEach(function(el) {{
      el.classList.remove("cell-sel", "cell-anchor");
    }});
    anchorPos = null; focusPos = null;
  }}
  function applySelection() {{
    tbody.querySelectorAll("td.cell-sel, td.cell-anchor").forEach(function(el) {{
      el.classList.remove("cell-sel", "cell-anchor");
    }});
    if (!anchorPos || !focusPos) return;
    const r1 = Math.min(anchorPos.r, focusPos.r), r2 = Math.max(anchorPos.r, focusPos.r);
    const c1 = Math.min(anchorPos.c, focusPos.c), c2 = Math.max(anchorPos.c, focusPos.c);
    const rows = tbody.querySelectorAll("tr");
    for (let r = r1; r <= r2; r++) {{
      const tr = rows[r]; if (!tr) continue;
      for (let c = c1; c <= c2; c++) {{
        const cell = tr.children[c]; if (!cell) continue;
        cell.classList.add("cell-sel");
        if (r === anchorPos.r && c === anchorPos.c) cell.classList.add("cell-anchor");
      }}
    }}
  }}
  function getSelectedText() {{
    if (!anchorPos || !focusPos) return {{ text: "", count: 0 }};
    const r1 = Math.min(anchorPos.r, focusPos.r), r2 = Math.max(anchorPos.r, focusPos.r);
    const c1 = Math.min(anchorPos.c, focusPos.c), c2 = Math.max(anchorPos.c, focusPos.c);
    const rows = tbody.querySelectorAll("tr");
    const lines = []; let count = 0;
    for (let r = r1; r <= r2; r++) {{
      const tr = rows[r]; if (!tr) continue;
      const vals = [];
      for (let c = c1; c <= c2; c++) {{
        const cell = tr.children[c]; if (!cell) continue;
        vals.push(cell.textContent.trim()); count++;
      }}
      lines.push(vals.join("\\t"));
    }}
    return {{ text: lines.join("\\n"), count: count }};
  }}
  function copySelectedToClipboard(ev) {{
    const res = getSelectedText();
    if (!res.count) return;
    if (ev && ev.clipboardData) {{
      ev.preventDefault(); ev.clipboardData.setData("text/plain", res.text);
      showToast("Copied " + res.count + (res.count === 1 ? " cell" : " cells"));
      return;
    }}
    const ta = document.createElement("textarea");
    ta.value = res.text; ta.style.position = "fixed"; ta.style.opacity = "0";
    ta.style.top = "0"; ta.style.left = "0";
    document.body.appendChild(ta); ta.focus(); ta.select();
    let ok = false;
    try {{ ok = document.execCommand("copy"); }} catch (_) {{ ok = false; }}
    document.body.removeChild(ta);
    if (!ok && navigator.clipboard && navigator.clipboard.writeText) {{
      navigator.clipboard.writeText(res.text).then(function() {{
        showToast("Copied " + res.count + (res.count === 1 ? " cell" : " cells"));
      }}).catch(function() {{}});
    }} else if (ok) {{
      showToast("Copied " + res.count + (res.count === 1 ? " cell" : " cells"));
    }}
  }}
  tbody.addEventListener("mousedown", function(e) {{
    if (e.button !== 0) return;
    hideTip();
    const td = e.target.closest("td"); if (!td) return;
    const pos = getCellPos(td); if (!pos) return;
    e.preventDefault(); window.focus();
    if (e.shiftKey && anchorPos) focusPos = pos;
    else {{ anchorPos = pos; focusPos = pos; isDragging = true; }}
    applySelection();
  }});
  tbody.addEventListener("mouseenter", function(e) {{
    if (!isDragging || !anchorPos) return;
    const td = e.target.closest("td"); if (!td) return;
    const pos = getCellPos(td); if (!pos) return;
    focusPos = pos; applySelection();
  }}, true);
  document.addEventListener("mouseup", function() {{ isDragging = false; }});
  document.addEventListener("keydown", function(e) {{
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "c") {{
      if (anchorPos && focusPos) {{ e.preventDefault(); copySelectedToClipboard(null); }}
    }} else if (e.key === "Escape") {{ clearSelection(); hideTip(); hideCtxMenu(); }}
  }});
  document.addEventListener("copy", function(e) {{
    if (anchorPos && focusPos) copySelectedToClipboard(e);
  }});
  let sortCol = -1, sortAsc = false;
  tbl.querySelectorAll("thead th").forEach(function(th) {{
    th.addEventListener("click", function() {{
      clearSelection();
      const col = parseInt(th.getAttribute("data-col"), 10);
      const isNum = th.getAttribute("data-type") === "num";
      if (sortCol === col) sortAsc = !sortAsc;
      else {{ sortCol = col; sortAsc = !isNum; }}
      tbl.querySelectorAll("thead th").forEach(function(h) {{ h.classList.remove("sort-asc", "sort-desc"); }});
      th.classList.add(sortAsc ? "sort-asc" : "sort-desc");
      const rows = Array.from(tbody.querySelectorAll("tr"));
      rows.sort(function(a, b) {{
        const av = a.children[col].getAttribute("data-val") || "";
        const bv = b.children[col].getAttribute("data-val") || "";
        if (isNum) {{
          const an = av === "" ? -Infinity : parseFloat(av);
          const bn = bv === "" ? -Infinity : parseFloat(bv);
          return sortAsc ? (an - bn) : (bn - an);
        }}
        return sortAsc ? av.localeCompare(bv) : bv.localeCompare(av);
      }});
      rows.forEach(function(r, idx) {{
        r.children[0].textContent = String(idx + 1);
        r.children[0].setAttribute("data-val", String(idx + 1));
        tbody.appendChild(r);
      }});
    }});
  }});
}})();
</script>
</body>
</html>"""

    st.iframe(html_doc, width="stretch", height=iframe_h)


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
        "smma_fast_len": int(sf.get("smma_fast_len", SMMA_FAST_LEN)),
        "smma_slow_len": int(sf.get("smma_slow_len", SMMA_SLOW_LEN)),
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
        int(sf.get("smma_fast_len", SMMA_FAST_LEN)),
        int(sf.get("smma_slow_len", SMMA_SLOW_LEN)),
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


def _key_field(provider: str) -> str:
    if provider == "Upstox":
        return "upstox_key"
    if provider == "AliceBlue":
        return "aliceblue_key"
    return "definedge_key"


def _parse_aliceblue_callback(pasted: str) -> Tuple[str, str]:
    qs = parse_qs(urlparse(pasted).query)
    low = {k.lower(): (v[0] if v else "") for k, v in qs.items()}
    return low.get("authcode", "").strip(), low.get("userid", "").strip()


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

    key_field = _key_field(api_provider)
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
        "120_sm",
    )
    res_sig_key = f"_scan_sig_{cache_label}"
    res_df_key = f"_scan_df_{cache_label}"
    charts_store_key = f"_charts_{cache_label}"
    if (not fetch_live) and st.session_state.get(res_sig_key) == res_sig and res_df_key in st.session_state and charts_store_key in st.session_state:
        return st.session_state[res_df_key]

    kwargs = _analyze_kwargs(sf)
    rows = []
    charts_map: Dict[str, Dict[str, Any]] = {}
    for inst in instruments:
        sym = inst["symbol"]
        nse_sym = inst["nse_symbol"]
        live_p = ltp_map.get(inst[key_field], 0.0)
        df_c = candle_map.get(sym)

        if df_c is not None and not df_c.empty:
            c_out: Dict[str, Any] = {}
            row = analyze_symbol_from_candles(
                symbol=sym,
                df_candles=df_c,
                live_ltp=live_p if live_p > 0 else None,
                chart_max_bars=120,
                chart_out=c_out,
                **kwargs,
            )
            if c_out.get("bars"):
                charts_map[sym] = c_out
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
        row["_chart_key"] = sym
        if cache_label == "stocks":
            row["Tradingview Scrip"] = f"NSE:{sym},"
            row["Trade Point Scrip"] = f"{sym}-EQ"
            row["Broker Scrip"] = f"{sym} EQ"
        rows.append(row)

    out_df = pd.DataFrame(rows)
    st.session_state[res_sig_key] = res_sig
    st.session_state[res_df_key] = out_df
    st.session_state[charts_store_key] = charts_map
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

    key_field = _key_field(api_provider)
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
                "aliceblue_key": rec.get("aliceblue_key", ""),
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
        "120_sm",
    )
    if (not fetch_live) and st.session_state.get("_fo_scan_sig") == fo_sig and "_fo_scan_df" in st.session_state and "_fo_charts" in st.session_state:
        return st.session_state["_fo_scan_df"]

    kwargs = _analyze_kwargs(sf)
    rows = []
    fo_charts_map: Dict[str, Dict[str, Any]] = {}
    for rec in df_fo.to_dict("records"):
        k = rec.get(key_field, "")
        live_p = float(ltp_map.get(k, 0.0) or 0.0)
        last_p = float(rec.get("LastPrice", 0.0) or 0.0)
        cur_c = float(rec.get("CurClose", 0.0) or 0.0)
        ltp = live_p if live_p > 0 else (last_p if last_p > 0 else cur_c)
        df_c = fo_candle_map.get(k)

        if df_c is not None and not df_c.empty:
            c_out = {}
            res = analyze_symbol_from_candles(
                symbol=str(rec["Symbol"]),
                df_candles=df_c,
                live_ltp=live_p if live_p > 0 else None,
                chart_max_bars=120,
                chart_out=c_out,
                **kwargs,
            )
            if k and c_out.get("bars"):
                fo_charts_map[k] = c_out
        else:
            res = analyze_symbol_from_ohlc(
                symbol=str(rec["Symbol"]),
                ltp=ltp,
                prev_day_close=float(rec.get("PrevDayClose", cur_c)),
                bo_prev_h=float(rec.get("BO_PrevHigh", np.nan)),
                bo_prev_l=float(rec.get("BO_PrevLow", np.nan)),
            )

        res["_chart_key"] = k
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
    st.session_state["_fo_charts"] = fo_charts_map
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


is_client_view = (
    has_secret("UPSTOX_ACCESS_TOKEN")
    or (has_secret("DEFINEDGE_API_TOKEN") and has_secret("DEFINEDGE_API_SECRET"))
    or (has_secret("ALICEBLUE_APP_CODE") and has_secret("ALICEBLUE_API_SECRET"))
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
    elif has_secret("ALICEBLUE_APP_CODE") and has_secret("ALICEBLUE_API_SECRET"):
        api_provider = "AliceBlue"
        ab_app = str(st.secrets["ALICEBLUE_APP_CODE"]).strip()
        ab_sec = str(st.secrets["ALICEBLUE_API_SECRET"]).strip()
        access_token = st.session_state.get("aliceblue_user_session", "")
        ws_creds = {}
        qp_low = {k.lower(): v for k, v in st.query_params.items()}
        if not access_token and qp_low.get("authcode") and qp_low.get("userid"):
            sess, msg = login_aliceblue_get_session(qp_low["userid"], qp_low["authcode"], ab_sec)
            st.query_params.clear()
            if sess:
                st.session_state["aliceblue_user_session"] = sess["user_session"]
                st.rerun()
            else:
                st.error(msg)
        if not access_token:
            render_header()
            st.info("🔒 AliceBlue Authentication Required")
            st.link_button("🔗 Login with AliceBlue", get_aliceblue_login_url(ab_app))
            pasted = st.text_input("Or paste Redirect URL (if not redirected back here)", type="password").strip()
            if pasted and st.button("Verify & Login"):
                ac, uid = _parse_aliceblue_callback(pasted)
                sess, msg = login_aliceblue_get_session(uid, ac, ab_sec)
                if sess:
                    st.session_state["aliceblue_user_session"] = sess["user_session"]
                    st.rerun()
                else:
                    st.error(msg)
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
        if creds.get("aliceblue_session") and not (creds.get("definedge_session_key") or creds.get("upstox_token")):
            default_provider_idx = 2
        elif creds.get("upstox_token") and not creds.get("definedge_session_key"):
            default_provider_idx = 1
        else:
            default_provider_idx = 0
        api_provider = st.radio("API Provider", ["Definedge", "Upstox", "AliceBlue"], index=default_provider_idx, horizontal=True)

        if api_provider == "Upstox":
            saved_tok = creds.get("upstox_token", "")
            access_token = st.text_input("Upstox Access Token", value=saved_tok, type="password")
            ws_creds = {}
            if access_token != saved_tok:
                creds["upstox_token"] = access_token
                save_api_creds(creds)
        elif api_provider == "AliceBlue":
            ws_creds = {}
            saved_ab_app = creds.get("aliceblue_app_code", "")
            saved_ab_sec = creds.get("aliceblue_api_secret", "")
            saved_ab_sess = creds.get("aliceblue_session", "")

            ab_app = st.text_input("AliceBlue App Key", value=saved_ab_app, type="password").strip()
            ab_sec = st.text_input("AliceBlue API Secret", value=saved_ab_sec, type="password").strip()

            if ab_app != saved_ab_app or ab_sec != saved_ab_sec:
                creds.update({
                    "aliceblue_app_code": ab_app,
                    "aliceblue_api_secret": ab_sec,
                    "aliceblue_session": "",
                })
                save_api_creds(creds)
                saved_ab_sess = ""

            access_token = saved_ab_sess
            qp_low = {k.lower(): v for k, v in st.query_params.items()}
            if not access_token and ab_app and ab_sec and qp_low.get("authcode") and qp_low.get("userid"):
                with st.spinner("Completing AliceBlue login..."):
                    session_data, msg = login_aliceblue_get_session(qp_low["userid"], qp_low["authcode"], ab_sec)
                st.query_params.clear()
                if session_data:
                    creds["aliceblue_session"] = session_data["user_session"]
                    creds["aliceblue_user_id"] = session_data.get("client_id", qp_low["userid"])
                    save_api_creds(creds)
                    st.success("Connected to AliceBlue!")
                    time.sleep(0.5)
                    st.rerun()
                else:
                    st.error(msg)

            if ab_app and ab_sec and not access_token:
                st.link_button("🔗 Login with AliceBlue", get_aliceblue_login_url(ab_app), use_container_width=True)
                pasted = st.text_input(
                    "Redirect URL (only if not auto-redirected)",
                    value="", type="password",
                    placeholder="http://localhost:8501/?authCode=...&userId=...",
                ).strip()
                if pasted and st.button("Verify & Login", use_container_width=True):
                    ac, uid = _parse_aliceblue_callback(pasted)
                    if not (ac and uid):
                        st.error("Paste the full redirect URL containing both authCode and userId.")
                    else:
                        with st.spinner("Verifying AliceBlue session..."):
                            session_data, msg = login_aliceblue_get_session(uid, ac, ab_sec)
                        if session_data:
                            creds["aliceblue_session"] = session_data["user_session"]
                            creds["aliceblue_user_id"] = session_data.get("client_id", uid)
                            save_api_creds(creds)
                            st.success("Connected to AliceBlue!")
                            time.sleep(0.5)
                            st.rerun()
                        else:
                            st.error(msg)
            elif access_token:
                st.success("Connected to AliceBlue ✅")
                if st.button("Logout of AliceBlue", use_container_width=True):
                    creds["aliceblue_session"] = ""
                    save_api_creds(creds)
                    st.rerun()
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
        saved_expiry_type = st.session_state.get("js_expiry_type_saved", "Current Month")
        target_expiry_idx = 0 if saved_expiry_type == "Current Month" else 1

        show_options_uploads = st.checkbox("Options", value=False, key="chk_ctrl_options_uploads")
        if show_options_uploads:
            st.subheader("1. Strike Selection (ATM)")
            expiry_type = st.radio(
                "Expiry",
                ["Current Month", "Next Month"],
                index=target_expiry_idx,
                horizontal=True,
                key="js_expiry_type",
            )
            st.session_state["js_expiry_type_saved"] = expiry_type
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

            st.subheader("2. Options Bhavcopy (F&O)")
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

        show_spot_uploads = st.checkbox("Spot", value=False, key="chk_ctrl_spot_uploads")
        if show_spot_uploads:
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

        st.markdown("---")
        st.header("Auto Refresh")
        auto_refresh = st.checkbox("Enable Auto-Refresh", value=True)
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
st.session_state["_outer_ran_he"] = True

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

render_header(
    provider=api_provider,
    is_live=bool(access_token),
    htf_info=htf_badge,
    target_exp=header_target_exp,
)

with st.container(key="js_tabs_refresh_bar"):
    if st.button(
        "🔄 Refresh",
        key="js_hover_refresh_btn",
        help="Refresh live LTP, candles & hover charts across Options, Spot, and HawkEye.",
    ):
        st.session_state["force_refresh_js"] = True
        st.rerun()

tab_fo, tab_eq, tab_he = st.tabs(
    ["⚡ Options", "📈 Spot", "🦅 HawkEye"],
    key="main_section_tabs",
    on_change="rerun",
)
_active_tab = st.session_state.get("main_section_tabs") or "⚡ Options"
is_options_tab = _active_tab == "⚡ Options"
is_eq_tab = _active_tab == "📈 Spot"
is_he_tab = _active_tab == "🦅 HawkEye"
_active_seg = "fo" if is_options_tab else ("eq" if is_eq_tab else "he")
sf = render_filter_sidebar(show_options_controls=(is_options_tab or is_he_tab), active_segment=_active_seg)

with tab_eq:
    if is_eq_tab:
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
                    spot_scope = "All Spot"
                use_spot_group = spot_scope == "Selected Group"
                if use_spot_group:
                    stock_syms = _get_group_symbols(cur_sf["group_sel"])
                    scope_label = cur_sf["group_sel"]
                else:
                    stock_syms = _get_all_fo_stock_symbols(fo_json_df)
                    scope_label = "All Spot"

                inst_cache_sig = (_file_sig(NSE_JSON_PATH), tuple(stock_syms))
                if st.session_state.get("_stock_inst_sig") != inst_cache_sig:
                    st.session_state["_stock_inst_list"] = resolve_stock_instruments(stock_syms, eq_df, idx_df)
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
                key_field = _key_field(api_provider)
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

            df_idx = pd.DataFrame()
            idx_sf = dict(cur_sf, filter_ltp_on=False)
            if cur_sf["show_idx_tb"]:
                idx_cache_sig = _file_sig(NSE_JSON_PATH)
                if st.session_state.get("_idx_inst_sig") != idx_cache_sig:
                    st.session_state["_idx_inst_list"] = resolve_index_instruments(idx_df)
                    st.session_state["_idx_inst_sig"] = idx_cache_sig
                idx_insts = st.session_state["_idx_inst_list"]
                df_idx = run_equity_index_scan(
                    idx_insts, idx_sf, api_provider, access_token, ws_creds,
                    use_candles=use_candles, cm_ohlc_map={},
                    fetch_live=should_fetch, cache_label="indices",
                )
                if not cur_sf["show_stock_tb"] and not df_idx.empty:
                    _render_kpis(df_idx, idx_sf, scope_label="Sector Indices")

            if cur_sf["show_stock_tb"] and cur_sf["show_idx_tb"]:
                c_stk, c_idx = st.columns(2)
                with c_stk:
                    _render_styled_table(
                        f"STOCKS: {scope_label}  |  TF: {cur_sf['scan_tf']}",
                        df_stocks, cur_sf, key_prefix="js_stocks", include_fo_cols=False,
                        charts_map=st.session_state.get("_charts_stocks"),
                    )
                with c_idx:
                    _render_styled_table(
                        f"INDICES  |  TF: {cur_sf['scan_tf']}",
                        df_idx, idx_sf, key_prefix="js_indices", include_fo_cols=False,
                        charts_map=st.session_state.get("_charts_indices"),
                    )
            elif cur_sf["show_stock_tb"]:
                _render_styled_table(
                    f"STOCKS: {scope_label}  |  TF: {cur_sf['scan_tf']}",
                    df_stocks, cur_sf, key_prefix="js_stocks", include_fo_cols=False,
                    charts_map=st.session_state.get("_charts_stocks"),
                )
            elif cur_sf["show_idx_tb"]:
                _render_styled_table(
                    f"INDICES  |  TF: {cur_sf['scan_tf']}",
                    df_idx, idx_sf, key_prefix="js_indices", include_fo_cols=False,
                    charts_map=st.session_state.get("_charts_indices"),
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
                        opt_scope = "All F&O"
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

                    key_field = _key_field(api_provider)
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
                                "aliceblue_key": rec.get("aliceblue_key", ""),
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
                    fo_charts = st.session_state.get("_fo_charts")
                    if layout_view == "↔️ Split":
                        c1, c2 = st.columns(2)
                        with c1:
                            _render_styled_table(
                                "📈 Calls (CE)", df_res[df_res["OptionType"] == "CE"],
                                fo_sf, key_prefix="js_fo_ce", include_fo_cols=True,
                                charts_map=fo_charts,
                            )
                        with c2:
                            _render_styled_table(
                                "📉 Puts (PE)", df_res[df_res["OptionType"] == "PE"],
                                fo_sf, key_prefix="js_fo_pe", include_fo_cols=True,
                                charts_map=fo_charts,
                            )
                    elif layout_view == "📈 CE Max":
                        _render_styled_table(
                            "📈 Calls (CE)", df_res[df_res["OptionType"] == "CE"],
                            fo_sf, key_prefix="js_fo_ce", include_fo_cols=True,
                            charts_map=fo_charts,
                        )
                    elif layout_view == "📉 PE Max":
                        _render_styled_table(
                            "📉 Puts (PE)", df_res[df_res["OptionType"] == "PE"],
                            fo_sf, key_prefix="js_fo_pe", include_fo_cols=True,
                            charts_map=fo_charts,
                        )

                render_fo_tab()


# =====================================================================
# HawkEye (CE | SPOT | PE) Triple-Chart View
# =====================================================================
def _render_hawkeye_table(
    rows_data: List[Dict[str, Any]],
    sf: Dict[str, Any],
    fo_charts: Dict[str, Dict[str, Any]],
    sp_charts: Dict[str, Dict[str, Any]],
) -> None:
    if not rows_data:
        st.info("No matching CE / SPOT / PE rows for the current filters.")
        return

    t = THEME
    is_dark = (THEME_MODE == "dark")
    hdr_bg = "#1e293b" if is_dark else "#f8fafc"
    row_hover = "rgba(148,163,184,0.12)" if is_dark else "rgba(15,23,42,0.04)"
    sel_bg = "rgba(56, 189, 248, 0.24)" if is_dark else "rgba(37, 99, 235, 0.16)"
    anchor_col = "#38bdf8" if is_dark else "#2563eb"
    toast_bg = "#0ea5e9" if is_dark else "#1d4ed8"
    div_col = "#475569" if is_dark else "#94a3b8"
    ce_hdr_bg = "rgba(22,163,74,0.16)" if is_dark else "rgba(22,163,74,0.10)"
    sp_hdr_bg = "rgba(56,189,248,0.16)" if is_dark else "rgba(37,99,235,0.09)"
    pe_hdr_bg = "rgba(220,38,38,0.16)" if is_dark else "rgba(220,38,38,0.10)"
    kpi_g, kpi_r = t["kpi_green"], t["kpi_red"]

    def _hex_to_rgba(hx: str, alpha: float) -> str:
        s = str(hx or "").strip().lstrip("#")
        if len(s) == 3:
            s = "".join(ch * 2 for ch in s)
        if len(s) != 6:
            return f"rgba(8, 153, 129, {alpha:.2f})"
        try:
            r, g, b = int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)
            return f"rgba({r}, {g}, {b}, {alpha:.2f})"
        except ValueError:
            return f"rgba(8, 153, 129, {alpha:.2f})"

    hc_enabled = bool(sf.get("hc_enabled", True))
    hc_bars_n = max(15, min(120, int(sf.get("hc_bars", 60))))
    hc_width_px = max(300, min(680, int(sf.get("hc_width", 560))))
    hc_cloud_alpha = max(0.0, min(0.85, float(sf.get("hc_cloud_opacity", 45)) / 100.0))
    hc_show_cloud = bool(sf.get("hc_show_cloud", True))
    hc_show_smma = bool(sf.get("hc_show_smma", False))
    hc_show_htfsma = bool(sf.get("hc_show_htfsma", True))
    hc_show_sm_pane = bool(sf.get("hc_show_sm_pane", True))
    hc_show_eq = bool(sf.get("hc_show_eq", False))
    hc_show_timer = bool(sf.get("hc_show_timer", False))
    hc_show_price_line = bool(sf.get("hc_show_price_line", True))

    hc_bg = "#0f172a" if is_dark else "#ffffff"
    hc_hdr_bg = "#1e293b" if is_dark else "#f8fafc"
    hc_border = "#334155" if is_dark else "#cbd5e1"
    hc_grid = "rgba(148,163,184,0.18)" if is_dark else "rgba(15,23,42,0.07)"
    hc_axis = "#94a3b8" if is_dark else "#334155"
    raw_bull = str(sf.get("hc_bull_color", "#ffffff"))
    raw_bear = str(sf.get("hc_bear_color", "#2e2e2e"))
    hc_bull_body = "#0f172a" if (is_dark and raw_bull.lower() in ("#ffffff", "#fff")) else raw_bull
    hc_bear_body = "#e2e8f0" if (is_dark and raw_bear.lower() in ("#2e2e2e", "#000000", "#000")) else raw_bear
    hc_candle_edge = "#cbd5e1" if is_dark else "#374151"
    hc_eq_col = "#cbd5e1" if is_dark else "#000000"
    raw_htf_col = str(sf.get("hc_htf_color", "#000000"))
    hc_htf_col = "#f8fafc" if (is_dark and raw_htf_col.lower() in ("#000000", "#000")) else raw_htf_col
    hc_sf_col = str(sf.get("hc_sf_color", "#089981"))
    hc_ss_col = str(sf.get("hc_ss_color", "#F23645"))
    hc_cloud_bull = _hex_to_rgba(str(sf.get("hc_cloud_bull_color", "#97d5ff")), hc_cloud_alpha)
    hc_cloud_bear = _hex_to_rgba(str(sf.get("hc_cloud_bear_color", "#f23645")), max(0.0, hc_cloud_alpha - 0.06))

    show_tv = bool(sf.get("he_chk_tv", False))
    show_tp = bool(sf.get("he_chk_tp", False))
    show_brk = bool(sf.get("he_chk_broker", False))
    n_sc = int(show_tv) + int(show_tp) + int(show_brk)
    g_span = 3 + n_sc

    def _esc(s: Any) -> str:
        return html_lib.escape("" if s is None else str(s), quote=True)

    def _fmt_num(v: Any, dec: int = 2) -> str:
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return "—"
        return f"{float(v):.{dec}f}"

    def _fmt_strike(v: Any) -> str:
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return "—"
        fv = float(v)
        return f"{int(fv)}" if fv.is_integer() else f"{fv:g}"

    def _fmt_pct(v: Any) -> str:
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return "—"
        return f"{float(v):+.2f}%"

    def _pct_style(v: Any) -> str:
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return ""
        fv = float(v)
        if fv > 0:
            return f' style="color:{kpi_g};"'
        if fv < 0:
            return f' style="color:{kpi_r};"'
        return ""

    def _sort_num(v: Any) -> str:
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return ""
        return str(float(v))

    def _pack_chart(c_raw: Optional[Dict[str, Any]], label: str, ltp_v: Any, pct_v: Any, sig_v: Any) -> Optional[Dict[str, Any]]:
        if not c_raw or not c_raw.get("bars"):
            return None
        return {
            "sym": label,
            "ltp": None if (ltp_v is None or (isinstance(ltp_v, float) and np.isnan(ltp_v))) else round(float(ltp_v), 2),
            "pct": None if (pct_v is None or (isinstance(pct_v, float) and np.isnan(pct_v))) else round(float(pct_v), 2),
            "sig": str(sig_v or "N/A"),
            "tf": c_raw["tf"],
            "tf_s": c_raw["tf_s"],
            "htf": c_raw.get("htf", ""),
            "sf_len": c_raw.get("sf_len", 11),
            "ss_len": c_raw.get("ss_len", 21),
            "bars": c_raw["bars"][-hc_bars_n:],
        }

    def _sc_tds(tv_v: str, tp_v: str, brk_v: str, add_div: bool) -> str:
        active = []
        if show_tv:
            active.append(("tv", tv_v))
        if show_tp:
            active.append(("tp", tp_v))
        if show_brk:
            active.append(("brk", brk_v))
        out = []
        for idx, (kind, val) in enumerate(active):
            is_last = add_div and (idx == len(active) - 1)
            cls_parts = ["td-sc"]
            if is_last:
                cls_parts.append("grp-div")
            if kind == "tv":
                cls_parts.append("td-tv")
                tv_clean = str(val or "").strip().rstrip(",").strip()
                tv_attr = f' data-tv="{_esc(tv_clean)}" title="Right-click for TradingView options"' if tv_clean else ""
                out.append(f'<td class="{" ".join(cls_parts)}" data-val="{_esc(val)}"{tv_attr}>{_esc(val or "—")}</td>')
            else:
                out.append(f'<td class="{" ".join(cls_parts)}" data-val="{_esc(val)}">{_esc(val or "—")}</td>')
        return "".join(out)

    def _sc_ths(base_idx: int, grp_prefix: str, add_div: bool) -> str:
        active = []
        if show_tv:
            active.append("TV Scrip")
        if show_tp:
            active.append("TP Scrip")
        if show_brk:
            active.append("Broker Scrip")
        out = []
        for idx, lbl in enumerate(active):
            cls_d = " grp-div" if (add_div and idx == len(active) - 1) else ""
            out.append(f'<th data-col="{base_idx + idx}" data-type="str" class="sub-th{cls_d}">{_esc(lbl)}</th>')
        return "".join(out)

    he_charts: Dict[str, Dict[str, Any]] = {}
    body_rows: List[str] = []
    for sr_i, r in enumerate(rows_data, start=1):
        sym = str(r["sym"])
        ce_k, pe_k = r.get("ce_key", ""), r.get("pe_key", "")
        ce_st = _fmt_strike(r.get("ce_strike"))
        pe_st = _fmt_strike(r.get("pe_strike"))
        ce_c = _pack_chart(fo_charts.get(ce_k), f"{sym} {ce_st} CE", r.get("ce_ltp"), r.get("ce_pct"), r.get("ce_sig")) if hc_enabled else None
        sp_c = _pack_chart(sp_charts.get(sym), f"{sym} SPOT", r.get("sp_ltp"), r.get("sp_pct"), r.get("sp_sig")) if hc_enabled else None
        pe_c = _pack_chart(fo_charts.get(pe_k), f"{sym} {pe_st} PE", r.get("pe_ltp"), r.get("pe_pct"), r.get("pe_sig")) if hc_enabled else None
        if ce_c or sp_c or pe_c:
            he_charts[sym] = {"ce": ce_c, "sp": sp_c, "pe": pe_c}

        has_ce = ce_c is not None
        has_sp = (ce_c is not None) or (sp_c is not None) or (pe_c is not None)
        has_pe = pe_c is not None
        ce_pct_cls = "td-num grp-div" if n_sc == 0 else "td-num"
        sp_pct_cls = "td-num grp-div" if n_sc == 0 else "td-num"

        ce_st_html = f'<span class="sym-hover">{_esc(ce_st)}</span>' if has_ce else _esc(ce_st)
        sp_sym_html = f'<span class="sym-hover">{_esc(sym)}</span>' if has_sp else _esc(sym)
        pe_st_html = f'<span class="sym-hover">{_esc(pe_st)}</span>' if has_pe else _esc(pe_st)

        row_html = (
            f'<tr>'
            f'<td class="td-sr" data-val="{sr_i}">{sr_i}</td>'
            f'<td class="td-num he-hov{" has-chart" if has_ce else ""}" data-val="{_sort_num(r.get("ce_strike"))}" data-sym="{_esc(sym)}" data-mode="ce">{ce_st_html}</td>'
            f'<td class="td-num" data-val="{_sort_num(r.get("ce_ltp"))}">{_fmt_num(r.get("ce_ltp"))}</td>'
            f'<td class="{ce_pct_cls}" data-val="{_sort_num(r.get("ce_pct"))}"{_pct_style(r.get("ce_pct"))}>{_fmt_pct(r.get("ce_pct"))}</td>'
            f'{_sc_tds(r.get("ce_tv", ""), r.get("ce_tp", ""), r.get("ce_brk", ""), add_div=True)}'
            f'<td class="td-sym he-hov{" has-chart" if has_sp else ""}" data-val="{_esc(sym)}" data-sym="{_esc(sym)}" data-mode="all">{sp_sym_html}</td>'
            f'<td class="td-num" data-val="{_sort_num(r.get("sp_ltp"))}">{_fmt_num(r.get("sp_ltp"))}</td>'
            f'<td class="{sp_pct_cls}" data-val="{_sort_num(r.get("sp_pct"))}"{_pct_style(r.get("sp_pct"))}>{_fmt_pct(r.get("sp_pct"))}</td>'
            f'{_sc_tds(r.get("sp_tv", ""), r.get("sp_tp", ""), r.get("sp_brk", ""), add_div=True)}'
            f'<td class="td-num he-hov{" has-chart" if has_pe else ""}" data-val="{_sort_num(r.get("pe_strike"))}" data-sym="{_esc(sym)}" data-mode="pe">{pe_st_html}</td>'
            f'<td class="td-num" data-val="{_sort_num(r.get("pe_ltp"))}">{_fmt_num(r.get("pe_ltp"))}</td>'
            f'<td class="td-num" data-val="{_sort_num(r.get("pe_pct"))}"{_pct_style(r.get("pe_pct"))}>{_fmt_pct(r.get("pe_pct"))}</td>'
            f'{_sc_tds(r.get("pe_tv", ""), r.get("pe_tp", ""), r.get("pe_brk", ""), add_div=False)}'
            f'</tr>'
        )
        body_rows.append(row_html)

    c_ce = 1
    c_sp = c_ce + g_span
    c_pe = c_sp + g_span
    sub_hdr = (
        f'<th data-col="{c_ce}" data-type="num" class="sub-th">Strike</th>'
        f'<th data-col="{c_ce+1}" data-type="num" class="sub-th">LTP</th>'
        f'<th data-col="{c_ce+2}" data-type="num" class="sub-th{" grp-div" if n_sc == 0 else ""}">% CHG</th>'
        f'{_sc_ths(c_ce+3, "CE", add_div=True)}'
        f'<th data-col="{c_sp}" data-type="str" class="sub-th col-sym">Symbol</th>'
        f'<th data-col="{c_sp+1}" data-type="num" class="sub-th">LTP</th>'
        f'<th data-col="{c_sp+2}" data-type="num" class="sub-th{" grp-div" if n_sc == 0 else ""}">% CHG</th>'
        f'{_sc_ths(c_sp+3, "SPOT", add_div=True)}'
        f'<th data-col="{c_pe}" data-type="num" class="sub-th">Strike</th>'
        f'<th data-col="{c_pe+1}" data-type="num" class="sub-th">LTP</th>'
        f'<th data-col="{c_pe+2}" data-type="num" class="sub-th">% CHG</th>'
        f'{_sc_ths(c_pe+3, "PE", add_div=False)}'
    )

    min_if_h = (415 if hc_show_sm_pane else 345) if he_charts else 285
    tbl_max_h = min(760, max(320 if he_charts else 240, 72 + len(rows_data) * 32))
    iframe_h = min(820, max(min_if_h, 80 + len(rows_data) * 32))
    charts_json = json.dumps(he_charts, separators=(",", ":")).replace("</", "<\\/")
    scan_tf_str = json.dumps(str(sf.get("scan_tf", "15")))

    html_doc = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<style>
  * {{ box-sizing: border-box; }}
  html, body {{
    margin: 0; padding: 0; background: transparent; color: {t['text']};
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    font-size: 13px;
  }}
  .wrap {{
    width: 100%; max-height: {tbl_max_h}px; overflow: auto;
    border: 1px solid {t['border']}; border-radius: 10px; background: {t['surface']};
  }}
  table.ht {{ width: 100%; border-collapse: collapse; table-layout: auto; }}
  table.ht thead th {{
    position: sticky; z-index: 5; background: {hdr_bg}; color: {t['text']};
    font-weight: 700; font-size: 11.5px; padding: 6px 9px;
    border-bottom: 1px solid {t['border']}; border-right: 1px solid {t['border']};
    text-align: center; white-space: nowrap; user-select: none;
  }}
  table.ht thead tr.grp-row th {{ top: 0; height: 28px; font-size: 11.5px; font-weight: 800; letter-spacing: 0.3px; padding: 6px 10px; }}
  table.ht thead tr.sub-row th {{ top: 28px; height: 28px; font-size: 11.5px; cursor: pointer; }}
  table.ht thead th.grp-ce {{ background: {ce_hdr_bg}; color: {kpi_g}; }}
  table.ht thead th.grp-sp {{ background: {sp_hdr_bg}; color: {t['text']}; }}
  table.ht thead th.grp-pe {{ background: {pe_hdr_bg}; color: {kpi_r}; }}
  table.ht thead th.col-sym {{ text-align: left; }}
  table.ht thead th.grp-div, table.ht tbody td.grp-div {{ border-right: 1px solid {t['border']}; }}
  table.ht thead th:last-child, table.ht tbody td:last-child {{ border-right: none; }}
  table.ht tbody td {{
    padding: 5px 9px; border-bottom: 1px solid {t['border']}; border-right: 1px solid {t['border']};
    text-align: center; font-weight: 600; font-size: 12.5px; white-space: nowrap; height: 31px;
    cursor: default; user-select: none; -webkit-user-select: none;
  }}
  table.ht tbody tr:last-child td {{ border-bottom: none; }}
  table.ht tbody tr:hover td {{ box-shadow: inset 0 0 0 9999px {row_hover}; }}
  table.ht tbody td.cell-sel {{ box-shadow: inset 0 0 0 9999px {sel_bg} !important; }}
  table.ht tbody td.cell-anchor {{ outline: 2px solid {anchor_col}; outline-offset: -2px; }}
  table.ht tbody td.td-sr {{ opacity: 0.6; font-size: 11.5px; width: 38px; font-variant-numeric: tabular-nums; }}
  table.ht tbody td.td-num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  table.ht tbody td.td-sym {{ text-align: left; font-weight: 800; }}
  table.ht tbody td.td-sc {{ font-size: 11.5px; opacity: 0.88; text-align: left; }}
  table.ht tbody td.td-tv {{ cursor: context-menu; }}
  table.ht tbody td.has-chart {{ cursor: pointer; }}
  .sym-hover {{ border-bottom: 1px dotted rgba(100,116,139,0.55); padding-bottom: 1px; }}
  table.ht tbody td.has-chart:hover .sym-hover {{ border-bottom-color: #089981; }}
  th.sort-asc::after {{ content: " ▲"; font-size: 10px; opacity: 0.7; }}
  th.sort-desc::after {{ content: " ▼"; font-size: 10px; opacity: 0.7; }}
  #copy-toast {{
    position: fixed; bottom: 12px; right: 14px; z-index: 10000; display: none;
    background: {toast_bg}; color: #fff; font-size: 11.5px; font-weight: 700;
    padding: 5px 10px; border-radius: 6px; box-shadow: 0 6px 18px rgba(0,0,0,0.22); pointer-events: none;
  }}
  #tv-ctx-menu {{
    position: fixed; display: none; z-index: 10050; min-width: 196px;
    background: {hc_bg}; color: {t['text']}; border: 1px solid {t['border']}; border-radius: 8px;
    box-shadow: {"0 14px 36px rgba(0,0,0,0.55)" if is_dark else "0 12px 32px rgba(15,23,42,0.18)"};
    padding: 5px; font-size: 12px;
  }}
  #tv-ctx-menu .ctx-hdr {{
    padding: 4px 8px 6px; margin-bottom: 3px; border-bottom: 1px solid {t['border']};
    font-weight: 800; font-size: 11px; opacity: 0.8; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
  }}
  #tv-ctx-menu a, #tv-ctx-menu button {{
    display: flex; align-items: center; gap: 7px; width: 100%; padding: 6px 8px; border: none; border-radius: 5px;
    background: transparent; color: {t['text']}; text-decoration: none; font-family: inherit;
    font-size: 12px; font-weight: 600; text-align: left; cursor: pointer;
  }}
  #tv-ctx-menu a:hover, #tv-ctx-menu button:hover {{ background: {"rgba(56,189,248,0.18)" if is_dark else "rgba(37,99,235,0.10)"}; }}
  #he-pop {{
    position: fixed; z-index: 9999; display: none; pointer-events: none;
    max-width: calc(100vw - 12px);
    background: transparent;
  }}
  .he-grid {{
    display: flex; gap: 6px; align-items: stretch; flex-wrap: nowrap;
  }}
  .hc-card {{
    flex: 1 1 0; min-width: 0;
    background: {hc_bg}; color: {t['text']};
    border: 1px solid {hc_border}; border-radius: 10px;
    box-shadow: 0 14px 36px rgba(15,23,42,0.24), 0 2px 6px rgba(15,23,42,0.12);
    overflow: hidden;
  }}
  .hc-hdr {{
    display: flex; align-items: center; justify-content: space-between; gap: 4px;
    padding: 4px 8px; background: {hc_hdr_bg}; border-bottom: 1px solid {hc_border}; font-size: 10.5px;
  }}
  .hc-sym {{ font-weight: 800; font-size: 11px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
  .hc-tf {{ font-size: 9.5px; font-weight: 700; padding: 1px 5px; border-radius: 999px; background: rgba(59,130,246,0.14); color: {('#60a5fa' if is_dark else '#1d4ed8')}; border: 1px solid rgba(59,130,246,0.28); white-space: nowrap; }}
  .hc-ltp {{ font-weight: 800; font-size: 10.5px; font-variant-numeric: tabular-nums; }}
  .hc-pct {{ font-weight: 700; font-size: 10px; font-variant-numeric: tabular-nums; }}
  .hc-sig {{ font-size: 9px; font-weight: 800; padding: 1px 5px; border-radius: 4px; white-space: nowrap; }}
  .hc-svg svg {{ display: block; width: 100%; height: auto; }}
</style>
</head>
<body>
<div class="wrap">
  <table class="ht" id="htbl">
    <thead>
      <tr class="grp-row">
        <th rowspan="2" data-col="0" data-type="num" style="cursor:pointer;">Sr.</th>
        <th colspan="{g_span}" class="grp-ce grp-div">📈 CE (Calls)</th>
        <th colspan="{g_span}" class="grp-sp grp-div">🏢 SPOT (Equity)</th>
        <th colspan="{g_span}" class="grp-pe">📉 PE (Puts)</th>
      </tr>
      <tr class="sub-row">{sub_hdr}</tr>
    </thead>
    <tbody>{"".join(body_rows)}</tbody>
  </table>
</div>
<div id="he-pop"></div>
<div id="tv-ctx-menu"></div>
<div id="copy-toast"></div>
<script>
(function() {{
  const DATA = {charts_json};
  const SCAN_TF = {scan_tf_str};
  const HC = {{
    grid: "{hc_grid}", axis: "{hc_axis}",
    bullBody: "{hc_bull_body}", bearBody: "{hc_bear_body}",
    edge: "{hc_candle_edge}", eq: "{hc_eq_col}", htf: "{hc_htf_col}",
    cBull: "{hc_cloud_bull}", cBear: "{hc_cloud_bear}",
    sf: "{hc_sf_col}", ss: "{hc_ss_col}",
    showCloud: {"true" if hc_show_cloud else "false"},
    showSmma: {"true" if hc_show_smma else "false"},
    showHtf: {"true" if hc_show_htfsma else "false"},
    showSmPane: {"true" if hc_show_sm_pane else "false"},
    showEq: {"true" if hc_show_eq else "false"},
    showTimer: {"true" if hc_show_timer else "false"},
    showPriceLine: {"true" if hc_show_price_line else "false"},
    dividerCol: "{hc_border}",
    width: {hc_width_px},
    dark: {"true" if is_dark else "false"}
  }};
  const tbl = document.getElementById("htbl");
  const tbody = tbl.querySelector("tbody");
  const pop = document.getElementById("he-pop");
  const ctxMenu = document.getElementById("tv-ctx-menu");
  const toast = document.getElementById("copy-toast");
  let anchorPos = null, focusPos = null, isDragging = false, toastTimer = null, activeKey = null;

  function esc(s) {{ return String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;"); }}
  function pad2(v) {{ return v < 10 ? "0" + v : "" + v; }}
  function fmtIst(ms) {{ const d = new Date(ms + 19800000); return pad2(d.getUTCHours()) + ":" + pad2(d.getUTCMinutes()); }}
  function fmtPrice(v) {{ if (v === null || v === undefined || isNaN(v)) return "—"; return Math.abs(v) >= 1000 ? v.toFixed(1) : v.toFixed(2); }}
  function fmtRem(tfS) {{
    if (!tfS || tfS >= 86400) return "";
    const ist = new Date(Date.now() + 19800000);
    const dow = ist.getUTCDay(), mins = ist.getUTCHours() * 60 + ist.getUTCMinutes();
    if (dow === 0 || dow === 6 || mins < 555 || mins >= 930) return "";
    const rem = tfS - (((mins * 60 + ist.getUTCSeconds()) - 33300) % tfS);
    return "(" + (tfS >= 3600 ? pad2(Math.floor(rem/3600))+":" : "") + pad2(Math.floor((rem%3600)/60)) + ":" + pad2(rem%60) + ")";
  }}
  function buildCloud(bars, xAt, yAt) {{
    const out = [];
    for (let i = 0; i < bars.length - 1; i++) {{
      const f1 = bars[i][5], s1 = bars[i][6], f2 = bars[i+1][5], s2 = bars[i+1][6];
      if (f1 === null || s1 === null || f2 === null || s2 === null) continue;
      const x1 = xAt(i), x2 = xAt(i+1), d1 = f1 - s1, d2 = f2 - s2;
      if ((d1 >= 0 && d2 >= 0) || (d1 <= 0 && d2 <= 0)) {{
        out.push('<polygon points="'+x1.toFixed(1)+','+yAt(f1).toFixed(1)+' '+x2.toFixed(1)+','+yAt(f2).toFixed(1)+' '+x2.toFixed(1)+','+yAt(s2).toFixed(1)+' '+x1.toFixed(1)+','+yAt(s1).toFixed(1)+'" fill="'+((d1+d2>=0)?HC.cBull:HC.cBear)+'"/>');
      }} else {{
        const t = d1 / (d1 - d2), xc = x1 + t * (x2 - x1), yc = yAt(f1 + t * (f2 - f1));
        out.push('<polygon points="'+x1.toFixed(1)+','+yAt(f1).toFixed(1)+' '+xc.toFixed(1)+','+yc.toFixed(1)+' '+x1.toFixed(1)+','+yAt(s1).toFixed(1)+'" fill="'+(d1>=0?HC.cBull:HC.cBear)+'"/>');
        out.push('<polygon points="'+xc.toFixed(1)+','+yc.toFixed(1)+' '+x2.toFixed(1)+','+yAt(f2).toFixed(1)+' '+x2.toFixed(1)+','+yAt(s2).toFixed(1)+'" fill="'+(d2>=0?HC.cBull:HC.cBear)+'"/>');
      }}
    }}
    return out.join("");
  }}
  function buildPath(bars, idx, xAt, yAt) {{
    let d = "", pen = false;
    for (let i = 0; i < bars.length; i++) {{
      const v = bars[i][idx];
      if (v === null || v === undefined || isNaN(v)) {{ pen = false; continue; }}
      d += (pen ? "L" : "M") + xAt(i).toFixed(1) + "," + yAt(v).toFixed(1); pen = true;
    }}
    return d;
  }}
  function resolvePills(pills, minY, maxY, gap) {{
    pills.sort(function(a, b) {{ return a.y - b.y; }});
    for (let i = 0; i < pills.length; i++) {{
      if (pills[i].y < minY) pills[i].y = minY;
      if (i > 0 && pills[i].y < pills[i-1].y + gap) pills[i].y = pills[i-1].y + gap;
    }}
    for (let i = pills.length - 1; i >= 0; i--) {{
      if (pills[i].y > maxY) pills[i].y = maxY;
      if (i < pills.length - 1 && pills[i].y > pills[i+1].y - gap) pills[i].y = pills[i+1].y - gap;
    }}
  }}
  function cardHtml(data, cardW) {{
    if (!data || !data.bars || !data.bars.length) return "";
    const bars = data.bars, n = bars.length, last = bars[n - 1];
    const pct = data.pct;
    const pctCol = (pct > 0) ? (HC.dark ? "#34d399" : "#059669") : ((pct < 0) ? (HC.dark ? "#fb7185" : "#dc2626") : HC.axis);
    const pctTxt = (pct !== null && pct !== undefined) ? ((pct >= 0 ? "+" : "") + pct.toFixed(2) + "%") : "";
    const sig = data.sig || "N/A";
    const sigBg = sig === "Up" ? "rgba(8,153,129,0.20)" : (sig === "Down" ? "rgba(242,54,69,0.20)" : (sig === "Zone" ? "rgba(59,130,246,0.18)" : "rgba(148,163,184,0.20)"));
    const sigFg = sig === "Up" ? (HC.dark?"#34d399":"#047857") : (sig === "Down" ? (HC.dark?"#fb7185":"#b91c1c") : (sig === "Zone" ? (HC.dark?"#60a5fa":"#1d4ed8") : HC.axis));

    const hasSm = HC.showSmPane && bars.some(function(b) {{ return b[8] !== null || b[9] !== null; }});
    const W = cardW, pL = 4, pR = 50, pT = HC.showTimer ? 22 : 8;
    const priceH = hasSm ? 174 : 186, smTop = pT + priceH + 6, smH = hasSm ? 68 : 0, xAxisH = 16;
    const H = hasSm ? (smTop + smH + xAxisH) : (pT + priceH + xAxisH);
    const pw = W - pL - pR, priceBot = pT + priceH;

    let yMin = Infinity, yMax = -Infinity, hiVal = -Infinity, loVal = Infinity;
    for (let i = 0; i < n; i++) {{
      const b = bars[i];
      if (b[2] > hiVal) hiVal = b[2]; if (b[3] < loVal) loVal = b[3];
      if (b[2] > yMax) yMax = b[2]; if (b[3] < yMin) yMin = b[3];
      for (let k = 5; k <= 7; k++) {{
        if ((k === 7 && !HC.showHtf) || ((k === 5 || k === 6) && !HC.showSmma && !HC.showCloud)) continue;
        if (b[k] !== null && b[k] !== undefined && !isNaN(b[k])) {{ if (b[k] > yMax) yMax = b[k]; if (b[k] < yMin) yMin = b[k]; }}
      }}
    }}
    if (!isFinite(yMin) || !isFinite(yMax)) return "";
    if (yMax <= yMin) {{ yMax += 1; yMin -= 1; }}
    const pad = (yMax - yMin) * 0.09; yMin -= pad; yMax += pad;
    const ySpan = yMax - yMin, slotW = pw / Math.max(1, n), bodyW = Math.max(1.8, Math.min(14, slotW * 0.64));
    const xAt = function(i) {{ return pL + (i + 0.5) * slotW; }};
    const yAt = function(v) {{ return pT + (1 - (v - yMin) / ySpan) * priceH; }};

    const parts = [];
    const showSess = (data.tf_s === 900 || data.tf_s === 1800);
    const dayStarts = []; let prevDk = null;
    for (let i = 0; i < n; i++) {{
      const d = new Date(bars[i][0] + 19800000), dk = d.getUTCFullYear()+"-"+d.getUTCMonth()+"-"+d.getUTCDate();
      if (prevDk !== null && dk !== prevDk) {{
        dayStarts.push({{ idx: i, day: String(d.getUTCDate()) }});
        if (showSess) {{
          const sx = (xAt(i) - slotW * 0.5).toFixed(1);
          parts.push('<line x1="'+sx+'" y1="'+pT+'" x2="'+sx+'" y2="'+(H-xAxisH)+'" stroke="'+(HC.dark?"rgba(148,163,184,0.28)":"rgba(100,116,139,0.42)")+'" stroke-width="0.8" stroke-dasharray="1.5,2.5"/>');
        }}
      }} else if (prevDk === null) dayStarts.push({{ idx: i, day: String(d.getUTCDate()) }});
      prevDk = dk;
    }}
    for (let ti = 0; ti <= 3; ti++) {{
      const val = yMin + (ti / 3) * ySpan, yy = yAt(val).toFixed(1);
      parts.push('<line x1="'+pL+'" y1="'+yy+'" x2="'+(W-pR)+'" y2="'+yy+'" stroke="'+HC.grid+'" stroke-width="0.8"/>');
      parts.push('<text x="'+(W-pR+4)+'" y="'+(parseFloat(yy)+3)+'" fill="'+HC.axis+'" font-size="8.2" font-variant-numeric="tabular-nums">'+fmtPrice(val)+'</text>');
    }}
    if (HC.showCloud) parts.push(buildCloud(bars, xAt, yAt));
    if (HC.showTimer) {{
      const cxB = ((xAt(0) + xAt(n-1))/2).toFixed(1), infoC = HC.dark ? "#e2e8f0" : "#1a1a1a";
      parts.push('<text x="'+cxB+'" y="10" fill="'+infoC+'" font-size="9" font-weight="700" text-anchor="middle">'+esc(data.tf||"")+' '+(fmtRem(data.tf_s)||"(00:00:00)")+'</text>');
    }}
    if (HC.showHtf) {{
      const hp = buildPath(bars, 7, xAt, yAt);
      if (hp) parts.push('<path d="'+hp+'" fill="none" stroke="'+HC.htf+'" stroke-width="1.05" stroke-dasharray="1.4,2.1"/>');
    }}
    for (let i = 0; i < n; i++) {{
      const b = bars[i], cx = xAt(i), yTop = yAt(Math.max(b[1], b[4])), yBot = yAt(Math.min(b[1], b[4]));
      parts.push('<line x1="'+cx.toFixed(1)+'" y1="'+yAt(b[2]).toFixed(1)+'" x2="'+cx.toFixed(1)+'" y2="'+yAt(b[3]).toFixed(1)+'" stroke="'+HC.edge+'" stroke-width="0.85"/>');
      parts.push('<rect x="'+(cx-bodyW/2).toFixed(1)+'" y="'+yTop.toFixed(1)+'" width="'+bodyW.toFixed(1)+'" height="'+Math.max(1.1, yBot-yTop).toFixed(1)+'" fill="'+(b[4]>=b[1]?HC.bullBody:HC.bearBody)+'" stroke="'+HC.edge+'" stroke-width="0.75"/>');
    }}
    if (HC.showEq && n > 1) {{
      for (let i = 0; i < n - 1; i++) {{
        const eqY = yAt((bars[i][2]+bars[i][3])/2).toFixed(1), x1 = (xAt(i)+bodyW/2).toFixed(1), x2 = (xAt(i+1)-bodyW/2).toFixed(1);
        if (parseFloat(x2) > parseFloat(x1)) parts.push('<line x1="'+x1+'" y1="'+eqY+'" x2="'+x2+'" y2="'+eqY+'" stroke="'+HC.eq+'" stroke-width="1" stroke-dasharray="1.2,2"/>');
      }}
    }}
    if (HC.showSmma) {{
      const sfp = buildPath(bars, 5, xAt, yAt), ssp = buildPath(bars, 6, xAt, yAt);
      if (sfp) parts.push('<path d="'+sfp+'" fill="none" stroke="'+HC.sf+'" stroke-width="1.05" stroke-dasharray="1.3,2"/>');
      if (ssp) parts.push('<path d="'+ssp+'" fill="none" stroke="'+HC.ss+'" stroke-width="1.05" stroke-dasharray="1.3,2"/>');
    }}
    const lc = last[4], ly = yAt(lc);
    if (HC.showPriceLine) parts.push('<line x1="'+pL+'" y1="'+ly.toFixed(1)+'" x2="'+(W-pR)+'" y2="'+ly.toFixed(1)+'" stroke="'+(HC.dark?"#f8fafc":"#111827")+'" stroke-width="0.85" stroke-dasharray="1.5,2"/>');
    const rPills = [];
    if (isFinite(hiVal)) rPills.push({{ y: yAt(hiVal), txt: fmtPrice(hiVal), bg: HC.dark?"#1e3a5f":"#dbeafe", fg: HC.dark?"#bfdbfe":"#1e3a8a" }});
    if (isFinite(loVal)) rPills.push({{ y: yAt(loVal), txt: fmtPrice(loVal), bg: HC.dark?"#1e3a5f":"#dbeafe", fg: HC.dark?"#bfdbfe":"#1e3a8a" }});
    if (HC.showHtf && last[7] !== null) rPills.push({{ y: yAt(last[7]), txt: fmtPrice(last[7]), bg: "#334155", fg: "#fff" }});
    if ((HC.showSmma || HC.showCloud) && last[6] !== null) rPills.push({{ y: yAt(last[6]), txt: fmtPrice(last[6]), bg: HC.ss, fg: "#fff" }});
    if ((HC.showSmma || HC.showCloud) && last[5] !== null) rPills.push({{ y: yAt(last[5]), txt: fmtPrice(last[5]), bg: HC.sf, fg: "#fff" }});
    if (HC.showPriceLine) rPills.push({{ y: ly, txt: fmtPrice(lc), bg: HC.dark?"#f8fafc":"#000", fg: HC.dark?"#0f172a":"#fff" }});
    resolvePills(rPills, pT + 5, priceBot - 5, 11);
    rPills.forEach(function(pl) {{
      parts.push('<rect x="'+(W-pR+1)+'" y="'+(pl.y-5.2).toFixed(1)+'" width="'+(pR-2)+'" height="10.4" rx="2" fill="'+pl.bg+'"/>');
      parts.push('<text x="'+(W-pR+3.5)+'" y="'+(pl.y+2.7).toFixed(1)+'" fill="'+pl.fg+'" font-size="7.8" font-weight="700">'+pl.txt+'</text>');
    }});
    if (hasSm) {{
      const smBot = smTop + smH;
      parts.push('<line x1="0" y1="'+(priceBot+3)+'" x2="'+W+'" y2="'+(priceBot+3)+'" stroke="'+HC.dividerCol+'" stroke-width="0.9"/>');
      let smMin = 15, smMax = 85;
      for (let i = 0; i < n; i++) {{
        if (bars[i][8] !== null) {{ if (bars[i][8] < smMin) smMin = bars[i][8]; if (bars[i][8] > smMax) smMax = bars[i][8]; }}
        if (bars[i][9] !== null) {{ if (bars[i][9] < smMin) smMin = bars[i][9]; if (bars[i][9] > smMax) smMax = bars[i][9]; }}
      }}
      smMin = Math.max(0, Math.floor(smMin - 4)); smMax = Math.min(100, Math.ceil(smMax + 4));
      const ySm = function(v) {{ return smTop + 3 + (1 - (v - smMin) / Math.max(10, smMax - smMin)) * (smH - 6); }};
      let bs = 0, ss = 0;
      const bgB = HC.dark ? "rgba(16,185,129,0.12)" : "rgba(34,197,94,0.09)", bgR = HC.dark ? "rgba(244,63,94,0.12)" : "rgba(239,68,68,0.09)";
      for (let i = 0; i < n; i++) {{
        const sv = bars[i][8], mv = bars[i][9]; let ns = bs;
        if (i > 0 && sv !== null && mv !== null && bars[i-1][8] !== null && bars[i-1][9] !== null) {{
          if (sv > mv && bars[i-1][8] <= bars[i-1][9]) ns = 1; else if (sv < mv && bars[i-1][8] >= bars[i-1][9]) ns = -1;
        }} else if (bs === 0 && sv !== null && mv !== null) ns = sv >= mv ? 1 : -1;
        if (ns !== bs && bs !== 0) {{
          const bx1 = Math.max(pL, xAt(ss)-slotW*0.5), bx2 = xAt(i)-slotW*0.5;
          parts.push('<rect x="'+bx1.toFixed(1)+'" y="'+smTop+'" width="'+Math.max(1,bx2-bx1).toFixed(1)+'" height="'+smH+'" fill="'+(bs===1?bgB:bgR)+'"/>');
          ss = i;
        }}
        bs = ns;
      }}
      if (bs !== 0) {{ const bx1 = Math.max(pL, xAt(ss)-slotW*0.5); parts.push('<rect x="'+bx1.toFixed(1)+'" y="'+smTop+'" width="'+Math.max(1,(W-pR)-bx1).toFixed(1)+'" height="'+smH+'" fill="'+(bs===1?bgB:bgR)+'"/>'); }}
      [{{v:80,c:"#ef4444"}},{{v:50,c:"#64748b"}},{{v:20,c:"#22c55e"}}].forEach(function(lv) {{
        if (lv.v < smMin || lv.v > smMax) return;
        const lyy = ySm(lv.v).toFixed(1);
        parts.push('<line x1="'+pL+'" y1="'+lyy+'" x2="'+(W-pR)+'" y2="'+lyy+'" stroke="'+lv.c+'" stroke-width="0.8" stroke-dasharray="2.5,2.5" opacity="0.85"/>');
      }});
      const sp1 = buildPath(bars, 8, xAt, ySm), sp2 = buildPath(bars, 9, xAt, ySm);
      if (sp1) parts.push('<path d="'+sp1+'" fill="none" stroke="#2962ff" stroke-width="1.15"/>');
      if (sp2) parts.push('<path d="'+sp2+'" fill="none" stroke="#9c27b0" stroke-width="1.15"/>');
      const lS = last[8], lM = last[9];
      parts.push('<text x="'+(pL+3)+'" y="'+(smTop+10)+'" font-size="8" font-weight="700" fill="'+HC.axis+'">SM <tspan fill="#2962ff">'+(lS!==null?lS.toFixed(1):"—")+'</tspan> <tspan fill="#9c27b0">'+(lM!==null?lM.toFixed(1):"—")+'</tspan></text>');
      const smP = [];
      if (lS !== null) smP.push({{ y: ySm(lS), txt: lS.toFixed(1), bg: "#2962ff", fg: "#fff" }});
      if (lM !== null) smP.push({{ y: ySm(lM), txt: lM.toFixed(1), bg: "#9c27b0", fg: "#fff" }});
      resolvePills(smP, smTop + 6, smBot - 6, 11);
      smP.forEach(function(pl) {{
        parts.push('<rect x="'+(W-pR+1)+'" y="'+(pl.y-5.1).toFixed(1)+'" width="'+(pR-2)+'" height="10.2" rx="2" fill="'+pl.bg+'"/>');
        parts.push('<text x="'+(W-pR+3.5)+'" y="'+(pl.y+2.6).toFixed(1)+'" fill="'+pl.fg+'" font-size="7.6" font-weight="700">'+pl.txt+'</text>');
      }});
    }}
    if (dayStarts.length > 1) {{
      let lx = -999;
      dayStarts.forEach(function(ds) {{
        const xx = xAt(ds.idx); if (xx - lx < 26) return;
        parts.push('<text x="'+xx.toFixed(1)+'" y="'+(H-4)+'" fill="'+HC.axis+'" font-size="8" font-weight="700" text-anchor="middle">'+ds.day+'</text>'); lx = xx;
      }});
    }} else {{
      const st = Math.max(1, Math.floor((n-1)/3));
      for (let xi = 0; xi < n; xi += st) {{
        parts.push('<text x="'+xAt(xi).toFixed(1)+'" y="'+(H-4)+'" fill="'+HC.axis+'" font-size="8" text-anchor="'+(xi===0?"start":"middle")+'">'+fmtIst(bars[xi][0])+'</text>');
      }}
    }}
    parts.push('<line x1="'+(W-pR)+'" y1="0" x2="'+(W-pR)+'" y2="'+(H-xAxisH)+'" stroke="'+HC.dividerCol+'" stroke-width="0.8"/>');
    parts.push('<line x1="0" y1="'+(H-xAxisH)+'" x2="'+W+'" y2="'+(H-xAxisH)+'" stroke="'+HC.dividerCol+'" stroke-width="0.8"/>');
    return '<div class="hc-card"><div class="hc-hdr"><div style="display:flex;align-items:center;gap:4px;min-width:0;"><span class="hc-sym">'+esc(data.sym)+'</span><span class="hc-tf">'+esc(data.tf)+'</span></div><div style="display:flex;align-items:center;gap:4px;white-space:nowrap;"><span class="hc-ltp">'+(data.ltp!==null?fmtPrice(data.ltp):fmtPrice(lc))+'</span><span class="hc-pct" style="color:'+pctCol+';">'+pctTxt+'</span><span class="hc-sig" style="background:'+sigBg+';color:'+sigFg+';">'+esc(sig)+'</span></div></div><div class="hc-svg"><svg viewBox="0 0 '+W+' '+H+'" xmlns="http://www.w3.org/2000/svg">'+parts.join("")+'</svg></div></div>';
  }}
  function hidePop() {{ pop.style.display = "none"; activeKey = null; }}
  function movePop(x, y) {{
    const pw = pop.offsetWidth || 400, ph = pop.offsetHeight || 260, vw = window.innerWidth, vh = window.innerHeight;
    let left = x + 14, top = y + 14;
    if (left + pw > vw - 6) left = Math.max(6, x - pw - 12);
    if (left + pw > vw - 6) left = Math.max(6, Math.floor((vw - pw) / 2));
    if (top + ph > vh - 6) top = Math.max(6, y - ph - 12);
    if (top + ph > vh - 6) top = Math.max(6, vh - ph - 6);
    if (top < 6) top = 6;
    pop.style.left = Math.round(left) + "px";
    pop.style.top = Math.round(top) + "px";
  }}
  function showPop(sym, mode, x, y) {{
    const entry = DATA[sym]; if (!entry || isDragging) return;
    const key = sym + "|" + mode;
    if (activeKey !== key) {{
      activeKey = key;
      const vw = window.innerWidth;
      if (mode === "all") {{
        const list = [entry.ce, entry.sp, entry.pe].filter(Boolean);
        if (!list.length) return;
        const cw = Math.max(250, Math.min(390, Math.floor((vw - 28) / list.length)));
        pop.style.width = Math.min(vw - 12, cw * list.length + 6 * (list.length - 1)) + "px";
        pop.innerHTML = '<div class="he-grid">' + list.map(function(d) {{ return cardHtml(d, cw); }}).join("") + '</div>';
      }} else {{
        const d = mode === "ce" ? entry.ce : entry.pe;
        if (!d) return;
        const cw = Math.max(280, Math.min(HC.width, vw - 16));
        pop.style.width = cw + "px";
        pop.innerHTML = cardHtml(d, cw);
      }}
      pop.style.display = "block";
    }}
    movePop(x, y);
  }}
  tbody.addEventListener("mouseover", function(e) {{
    const td = e.target.closest("td.he-hov.has-chart"); if (!td) return;
    showPop(td.getAttribute("data-sym"), td.getAttribute("data-mode"), e.clientX, e.clientY);
  }});
  tbody.addEventListener("mousemove", function(e) {{
    const td = e.target.closest("td.he-hov.has-chart");
    if (!td) {{ if (activeKey) hidePop(); return; }}
    if (pop.style.display === "block" && activeKey === (td.getAttribute("data-sym") + "|" + td.getAttribute("data-mode"))) movePop(e.clientX, e.clientY);
    else showPop(td.getAttribute("data-sym"), td.getAttribute("data-mode"), e.clientX, e.clientY);
  }});
  tbody.addEventListener("mouseout", function(e) {{
    const td = e.target.closest("td.he-hov.has-chart"); if (!td) return;
    if (!td.contains(e.relatedTarget)) hidePop();
  }});

  function showToast(msg) {{
    toast.textContent = msg; toast.style.display = "block";
    if (toastTimer) clearTimeout(toastTimer);
    toastTimer = setTimeout(function() {{ toast.style.display = "none"; }}, 1200);
  }}
  function hideCtxMenu() {{ if (ctxMenu) ctxMenu.style.display = "none"; }}
  tbody.addEventListener("contextmenu", function(e) {{
    const td = e.target.closest("td.td-tv"); if (!td) return;
    const tvSym = (td.getAttribute("data-tv") || "").trim(); if (!tvSym || tvSym === "—") return;
    e.preventDefault(); e.stopPropagation(); hidePop();
    const url = "https://in.tradingview.com/chart/?symbol=" + encodeURIComponent(tvSym) + "&interval=" + encodeURIComponent(SCAN_TF);
    ctxMenu.innerHTML = '<div class="ctx-hdr">' + esc(tvSym) + '</div><a href="' + url + '" target="_blank" rel="noopener noreferrer" data-ctx-close="1">📈 Open Chart (' + esc(SCAN_TF) + ')</a><button type="button" data-ctx-copy="' + esc(tvSym) + '">📋 Copy Ticker</button>';
    ctxMenu.style.display = "block";
    let l = e.clientX + 4, tp = e.clientY + 4;
    if (l + 205 > window.innerWidth - 6) l = Math.max(6, e.clientX - 209);
    if (tp + 110 > window.innerHeight - 6) tp = Math.max(6, e.clientY - 114);
    ctxMenu.style.left = Math.round(l) + "px"; ctxMenu.style.top = Math.round(tp) + "px";
  }});
  ctxMenu.addEventListener("click", function(e) {{
    const cb = e.target.closest("[data-ctx-copy]");
    if (cb) {{
      const txt = cb.getAttribute("data-ctx-copy") || "";
      const ta = document.createElement("textarea"); ta.value = txt; ta.style.position = "fixed"; ta.style.opacity = "0";
      document.body.appendChild(ta); ta.focus(); ta.select();
      try {{ document.execCommand("copy"); showToast("Copied " + txt); }} catch (_) {{}}
      document.body.removeChild(ta); hideCtxMenu(); return;
    }}
    if (e.target.closest("[data-ctx-close]")) setTimeout(hideCtxMenu, 30);
  }});
  const wrapEl = document.querySelector(".wrap");
  if (wrapEl) wrapEl.addEventListener("scroll", function() {{ hidePop(); hideCtxMenu(); }}, {{ passive: true }});

  function getCellPos(td) {{
    if (!td || !td.parentElement) return null;
    const rows = Array.from(tbody.querySelectorAll("tr"));
    const r = rows.indexOf(td.parentElement), c = td.cellIndex;
    return (r < 0 || c < 0) ? null : {{ r: r, c: c }};
  }}
  function clearSel() {{
    tbody.querySelectorAll("td.cell-sel, td.cell-anchor").forEach(function(el) {{ el.classList.remove("cell-sel", "cell-anchor"); }});
    anchorPos = null; focusPos = null;
  }}
  function applySel() {{
    tbody.querySelectorAll("td.cell-sel, td.cell-anchor").forEach(function(el) {{ el.classList.remove("cell-sel", "cell-anchor"); }});
    if (!anchorPos || !focusPos) return;
    const r1 = Math.min(anchorPos.r, focusPos.r), r2 = Math.max(anchorPos.r, focusPos.r);
    const c1 = Math.min(anchorPos.c, focusPos.c), c2 = Math.max(anchorPos.c, focusPos.c);
    const rows = tbody.querySelectorAll("tr");
    for (let r = r1; r <= r2; r++) {{
      const tr = rows[r]; if (!tr) continue;
      for (let c = c1; c <= c2; c++) {{
        const cell = tr.children[c]; if (!cell) continue;
        cell.classList.add("cell-sel");
        if (r === anchorPos.r && c === anchorPos.c) cell.classList.add("cell-anchor");
      }}
    }}
  }}
  function copySel(ev) {{
    if (!anchorPos || !focusPos) return;
    const r1 = Math.min(anchorPos.r, focusPos.r), r2 = Math.max(anchorPos.r, focusPos.r);
    const c1 = Math.min(anchorPos.c, focusPos.c), c2 = Math.max(anchorPos.c, focusPos.c);
    const rows = tbody.querySelectorAll("tr"); const lines = []; let count = 0;
    for (let r = r1; r <= r2; r++) {{
      const tr = rows[r]; if (!tr) continue; const vals = [];
      for (let c = c1; c <= c2; c++) {{ const cell = tr.children[c]; if (!cell) continue; vals.push(cell.textContent.trim()); count++; }}
      lines.push(vals.join("\\t"));
    }}
    if (!count) return;
    const text = lines.join("\\n");
    if (ev && ev.clipboardData) {{ ev.preventDefault(); ev.clipboardData.setData("text/plain", text); showToast("Copied " + count + (count===1?" cell":" cells")); return; }}
    const ta = document.createElement("textarea"); ta.value = text; ta.style.position = "fixed"; ta.style.opacity = "0";
    document.body.appendChild(ta); ta.focus(); ta.select();
    try {{ document.execCommand("copy"); showToast("Copied " + count + (count===1?" cell":" cells")); }} catch (_) {{}}
    document.body.removeChild(ta);
  }}
  tbody.addEventListener("mousedown", function(e) {{
    if (e.button !== 0) return; hidePop();
    const td = e.target.closest("td"); if (!td) return;
    const pos = getCellPos(td); if (!pos) return;
    e.preventDefault(); window.focus();
    if (e.shiftKey && anchorPos) focusPos = pos; else {{ anchorPos = pos; focusPos = pos; isDragging = true; }}
    applySel();
  }});
  tbody.addEventListener("mouseenter", function(e) {{
    if (!isDragging || !anchorPos) return;
    const td = e.target.closest("td"); if (!td) return;
    const pos = getCellPos(td); if (!pos) return;
    focusPos = pos; applySel();
  }}, true);
  document.addEventListener("mouseup", function() {{ isDragging = false; }});
  document.addEventListener("mousedown", function(e) {{ if (!ctxMenu.contains(e.target)) hideCtxMenu(); }});
  document.addEventListener("keydown", function(e) {{
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "c") {{ if (anchorPos && focusPos) {{ e.preventDefault(); copySel(null); }} }}
    else if (e.key === "Escape") {{ clearSel(); hidePop(); hideCtxMenu(); }}
  }});
  document.addEventListener("copy", function(e) {{ if (anchorPos && focusPos) copySel(e); }});

  let sortCol = -1, sortAsc = false;
  tbl.querySelectorAll("thead th[data-col]").forEach(function(th) {{
    th.addEventListener("click", function() {{
      clearSel();
      const col = parseInt(th.getAttribute("data-col"), 10);
      const isNum = th.getAttribute("data-type") === "num";
      if (sortCol === col) sortAsc = !sortAsc; else {{ sortCol = col; sortAsc = !isNum; }}
      tbl.querySelectorAll("thead th").forEach(function(h) {{ h.classList.remove("sort-asc", "sort-desc"); }});
      th.classList.add(sortAsc ? "sort-asc" : "sort-desc");
      const rows = Array.from(tbody.querySelectorAll("tr"));
      rows.sort(function(a, b) {{
        const av = a.children[col].getAttribute("data-val") || "", bv = b.children[col].getAttribute("data-val") || "";
        if (isNum) {{ const an = av === "" ? -Infinity : parseFloat(av), bn = bv === "" ? -Infinity : parseFloat(bv); return sortAsc ? (an - bn) : (bn - an); }}
        return sortAsc ? av.localeCompare(bv) : bv.localeCompare(av);
      }});
      rows.forEach(function(r, idx) {{
        r.children[0].textContent = String(idx + 1);
        r.children[0].setAttribute("data-val", String(idx + 1));
        tbody.appendChild(r);
      }});
    }});
  }});
}})();
</script>
</body>
</html>"""

    st.iframe(html_doc, width="stretch", height=iframe_h)


# =====================================================================
# TAB 3: 🦅 HawkEye (CE | SPOT | PE)
# =====================================================================
with tab_he:
    if not is_he_tab:
        st.caption("Open the **🦅 HawkEye** tab to compare CE, SPOT & PE charts side by side.")
    elif not os.path.exists(FILES["FO_Bhavcopy"]):
        st.info("Fetch or upload '2. Options Bhavcopy (F&O)' in the sidebar to use HawkEye.")
    else:
        strike_file_he = FILES["Strike_Selection"] if os.path.exists(FILES["Strike_Selection"]) else None
        df_fo_he, _, _ = _cached_fo_bhavcopy(
            FILES["FO_Bhavcopy"],
            _file_sig(FILES["FO_Bhavcopy"]),
            strike_file_he,
            _file_sig(strike_file_he),
            _file_sig(NSE_JSON_PATH),
            target_expiry_idx,
            sf["bo_period"],
            fo_json_df,
        )
        if df_fo_he.empty:
            st.warning("No ATM option rows matched between F&O Bhavcopy and NSE.json.")
        else:
            @st.fragment(run_every=run_every)
            def render_hawkeye_tab() -> None:
                outer_ran_he = st.session_state.pop("_outer_ran_he", False)
                should_fetch_he = force_refresh or (not outer_ran_he) or (not st.session_state.get("_he_loaded_once", False))
                st.session_state["_he_loaded_once"] = True

                cur_sf = st.session_state.get("js_filters", dict(DEFAULT_FILTERS))
                he_sf = dict(cur_sf, filter_ltp_on=False)

                if he_sf.get("use_stock_group", False):
                    _he_opts = ["All F&O", "Selected Group"]
                    _he_saved = st.session_state.get("_he_scope_choice", "Selected Group")
                    he_scope = st.radio(
                        "HawkEye Scope",
                        options=_he_opts,
                        index=_he_opts.index(_he_saved) if _he_saved in _he_opts else 1,
                        horizontal=True,
                        format_func=lambda x: f"Selected Group ({he_sf['group_sel']})" if x == "Selected Group" else x,
                        on_change=lambda: st.session_state.__setitem__("_he_scope_choice", st.session_state.get("he_scope_radio_grp", "Selected Group")),
                        key="he_scope_radio_grp",
                        label_visibility="collapsed",
                    )
                else:
                    he_scope = "All F&O"

                scoped_fo = df_fo_he.copy()
                if he_scope == "Selected Group" and he_sf["group_sel"] != "All Groups":
                    grp_syms = set(_get_group_symbols(he_sf["group_sel"]))
                    scoped_fo = scoped_fo[scoped_fo["Symbol"].isin(grp_syms)].copy()
                ms_raw = str(he_sf.get("min_strike", "")).strip()
                if ms_raw and "StrikePrice" in scoped_fo.columns:
                    try:
                        scoped_fo = scoped_fo[scoped_fo["StrikePrice"] >= float(ms_raw)]
                    except ValueError:
                        pass
                ml_raw = str(he_sf.get("max_lot", "")).strip()
                if ml_raw and "Lot Size" in scoped_fo.columns:
                    try:
                        scoped_fo = scoped_fo[scoped_fo["Lot Size"] <= float(ml_raw)]
                    except ValueError:
                        pass
                q_search = str(he_sf.get("search", "") or "").strip().upper()
                if q_search:
                    scoped_fo = scoped_fo[scoped_fo["Symbol"].astype(str).str.upper().str.contains(q_search, na=False)].copy()

                if scoped_fo.empty:
                    st.info("No F&O symbols match the current filters.")
                    return

                if not access_token:
                    st.warning(
                        f"Not logged in for today ({get_ist_now().strftime('%Y-%m-%d')}) — showing Bhavcopy EOD `% CHG`. "
                        f"Log in with **{api_provider}** in the left sidebar to load live CE / SPOT / PE hover charts."
                    )

                # 1) Reuse F&O scan & candle cache
                df_fo_res = run_fo_jstt_scan(
                    scoped_fo, he_sf, api_provider, access_token, ws_creds,
                    use_candles=use_candles,
                    fetch_live=should_fetch_he,
                    auto_fetch_candles=True,
                )
                # 2) Reuse Spot scan & candle cache (with idx_df fallback for indices)
                he_syms = sorted(scoped_fo["Symbol"].dropna().unique().tolist())
                he_spot_insts = resolve_stock_instruments(he_syms, eq_df, idx_df)
                cm_ohlc_he = _cached_cm_ohlc(FILES["CM_Bhavcopy"], _file_sig(FILES["CM_Bhavcopy"]), he_sf["bo_period"])
                df_sp_res = run_equity_index_scan(
                    he_spot_insts, he_sf, api_provider, access_token, ws_creds,
                    use_candles=use_candles, cm_ohlc_map=cm_ohlc_he,
                    fetch_live=should_fetch_he, cache_label="stocks",
                    auto_fetch_candles=True,
                )

                fo_charts = st.session_state.get("_fo_charts", {})
                sp_charts = st.session_state.get("_charts_stocks", {})

                ce_by_sym: Dict[str, Dict[str, Any]] = {}
                pe_by_sym: Dict[str, Dict[str, Any]] = {}
                if not df_fo_res.empty:
                    for rec in df_fo_res.to_dict("records"):
                        sym = str(rec.get("Symbol", ""))
                        if not sym:
                            continue
                        if rec.get("OptionType") == "CE":
                            ce_by_sym[sym] = rec
                        elif rec.get("OptionType") == "PE":
                            pe_by_sym[sym] = rec

                sp_by_sym: Dict[str, Dict[str, Any]] = {}
                if not df_sp_res.empty:
                    for rec in df_sp_res.to_dict("records"):
                        sym = str(rec.get("Symbol", ""))
                        if sym:
                            sp_by_sym[sym] = rec

                combined: List[Dict[str, Any]] = []
                for sym in he_syms:
                    ce_r = ce_by_sym.get(sym, {})
                    pe_r = pe_by_sym.get(sym, {})
                    sp_r = sp_by_sym.get(sym, {})
                    combined.append({
                        "sym": sym,
                        "ce_key": str(ce_r.get("_chart_key", "") or ""),
                        "ce_strike": ce_r.get("StrikePrice"),
                        "ce_ltp": ce_r.get("LTP"),
                        "ce_pct": ce_r.get("% CHG"),
                        "ce_sig": ce_r.get("JSTT Cloud", "N/A"),
                        "ce_tv": str(ce_r.get("Tradingview Scrip", "") or ""),
                        "ce_tp": str(ce_r.get("Trade Point Scrip", "") or ""),
                        "ce_brk": str(ce_r.get("Broker Scrip", "") or ""),
                        "sp_ltp": sp_r.get("LTP"),
                        "sp_pct": sp_r.get("% CHG"),
                        "sp_sig": sp_r.get("JSTT Cloud", "N/A"),
                        "sp_tv": str(sp_r.get("Tradingview Scrip", f"NSE:{sym},") or f"NSE:{sym},"),
                        "sp_tp": str(sp_r.get("Trade Point Scrip", f"{sym}-EQ") or f"{sym}-EQ"),
                        "sp_brk": str(sp_r.get("Broker Scrip", f"{sym} EQ") or f"{sym} EQ"),
                        "pe_key": str(pe_r.get("_chart_key", "") or ""),
                        "pe_strike": pe_r.get("StrikePrice"),
                        "pe_ltp": pe_r.get("LTP"),
                        "pe_pct": pe_r.get("% CHG"),
                        "pe_sig": pe_r.get("JSTT Cloud", "N/A"),
                        "pe_tv": str(pe_r.get("Tradingview Scrip", "") or ""),
                        "pe_tp": str(pe_r.get("Trade Point Scrip", "") or ""),
                        "pe_brk": str(pe_r.get("Broker Scrip", "") or ""),
                    })

                sort_opt = str(cur_sf.get("sort_by", "Percentage"))
                if sort_opt == "Alphabetical":
                    combined.sort(key=lambda r: r["sym"])
                elif sort_opt == "Price":
                    combined.sort(key=lambda r: float(r["sp_ltp"]) if (r["sp_ltp"] is not None and not np.isnan(r["sp_ltp"])) else -1e18, reverse=True)
                else:
                    combined.sort(key=lambda r: float(r["sp_pct"]) if (r["sp_pct"] is not None and not np.isnan(r["sp_pct"])) else -1e18, reverse=True)

                ce_ld = sum(1 for r in combined if r["ce_key"] and r["ce_key"] in fo_charts)
                sp_ld = sum(1 for r in combined if r["sym"] in sp_charts)
                pe_ld = sum(1 for r in combined if r["pe_key"] and r["pe_key"] in fo_charts)
                _tf_raw = str(he_sf.get("scan_tf", "15"))
                _tf_lbl = f"{_tf_raw}m" if _tf_raw.isdigit() else _tf_raw
                he_csv_rows = []
                for idx_r, r in enumerate(combined, start=1):
                    row_csv: Dict[str, Any] = {
                        "Sr.": idx_r,
                        "CE Strike": r.get("ce_strike"),
                        "CE LTP": r.get("ce_ltp"),
                        "CE % CHG": r.get("ce_pct"),
                        "Symbol": r.get("sym"),
                        "SPOT LTP": r.get("sp_ltp"),
                        "SPOT % CHG": r.get("sp_pct"),
                        "PE Strike": r.get("pe_strike"),
                        "PE LTP": r.get("pe_ltp"),
                        "PE % CHG": r.get("pe_pct"),
                    }
                    if cur_sf.get("he_chk_tv", False):
                        row_csv["CE TV Scrip"] = r.get("ce_tv", "")
                        row_csv["SPOT TV Scrip"] = r.get("sp_tv", "")
                        row_csv["PE TV Scrip"] = r.get("pe_tv", "")
                    if cur_sf.get("he_chk_tp", False):
                        row_csv["CE TP Scrip"] = r.get("ce_tp", "")
                        row_csv["SPOT TP Scrip"] = r.get("sp_tp", "")
                        row_csv["PE TP Scrip"] = r.get("pe_tp", "")
                    if cur_sf.get("he_chk_broker", False):
                        row_csv["CE Broker Scrip"] = r.get("ce_brk", "")
                        row_csv["SPOT Broker Scrip"] = r.get("sp_brk", "")
                        row_csv["PE Broker Scrip"] = r.get("pe_brk", "")
                    he_csv_rows.append(row_csv)
                he_csv_bytes = pd.DataFrame(he_csv_rows).to_csv(index=False).encode("utf-8") if he_csv_rows else b""
                he_fname = f"js_hawkeye_{get_ist_now().strftime('%Y-%m-%d_%H-%M-%S')}.csv"

                with st.container(horizontal=True, vertical_alignment="center", gap="small", key="hdr_row_js_hawkeye"):
                    st.markdown(
                        f'<div class="js-section-hdr js-section-hdr-spot">'
                        f'<span>🦅 HawkEye (CE · SPOT · PE) · TF: {_tf_lbl}</span>'
                        f'<span class="js-count-pill js-count-pill-spot">{len(combined)} symbols · Charts: CE {ce_ld} · SPOT {sp_ld} · PE {pe_ld}</span>'
                        f'</div>',
                        unsafe_allow_html=True,
                        width="stretch",
                    )
                    st.download_button(
                        "📥 CSV",
                        data=he_csv_bytes,
                        file_name=he_fname,
                        mime="text/csv",
                        key="dl_js_hawkeye",
                        disabled=not he_csv_rows,
                        help=f"Download as {he_fname}",
                    )

                _render_hawkeye_table(combined, cur_sf, fo_charts, sp_charts)

            render_hawkeye_tab()
