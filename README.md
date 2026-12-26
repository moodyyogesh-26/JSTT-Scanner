# JSTT Scanner v7.0

Streamlit multi-asset **JSTT Scanner v7.0** combining the Definedge/Upstox API integration, daily `NSE.json` auto-updater, NSE Bhavcopy fetcher/uploader, and docked filter UI from **Camarilla Filter**, **Q-Trend Filter**, and **Option Filter** with the full **JSTT-SM.txt** Pine Script v6 engine.

## Features
- **JSTT Engine (`jstt.py`)**
  - **Strength Meter**: `EMA(Close, 14)` → `RSI(14)` → `EMA(21)` (`SMA`/`EMA`/`WMA`/`RMA` configurable under Engine Settings)
  - **JSTT Cloud**: `SMMA Fast (11)` & `SMMA Slow (21)` (`ta.rma`) compared with dynamic/manual **HTFSMA** (`noZigZag`, `htf_lenBase = 21`)
  - **JSTT Cloud Signals**: `Up` (above Cloud & HTFSMA), `Down` (below Cloud & HTFSMA), `Zone` (between Cloud & HTFSMA), `► Inside` (inside Cloud)
  - **SM (Strength Meter Crossover)**: Crossover timestamp & direction with `SM Back Days (0–9)`, `SM Rows Filled` toggle, `SM Time Range` filter, `SM Crossover Extremes` (`≥ 80` / `≤ 20`) hard filter, and 30-minute yellow recent highlight
  - **CR (HTF Cloud Crossover)**: `SMMA(11)` crossing `HTFSMA` timestamp & direction with independent `CR Back Days (0–9)`
  - **BO (`PD` / `PW` / `PM`)**: Previous Day/Week/Month High/Low breakout timestamp filtered by minimum candle body `%` (default `0.33%`)
  - **Meter Line Purple Highlight**: Optional highlight when Meter Line is between `meter_lower` and `meter_upper` (`60–70`)
  - All 8 sort modes: `Percentage`, `Alphabetical`, `Price`, `Meter Line`, `JSTT Cloud`, `SM Time`, `CR Time`, `BO Time`
- **Spot & Indices Tab**
  - All 15 stock groups (`High Alpha 1`, `High Alpha 2`, `Banks`, `IT`, `Auto`, `Healthcare`, `Finance`, `Realty`, `Metal`, `Energy`, `PSE`, `FMCG`, `Service`, `Infra`, `Consumer Durables`) + `All Groups` + `All Spot` (full F&O universe)
  - All 13 NSE sector indices (`show_idx_tb` toggle)
  - Timeframes: `5`, `15` (default), `30`, `60`, `120`, `240`, `D`
  - Graceful fallback to **NSE CM Bhavcopy** when offline
- **Options Tab**
  - Near / Next month ATM `CE` & `PE` options from NSE UDiFF F&O Bhavcopy + `NSE.json`
  - `Split`, `CE Max`, and `PE Max` layouts, `Min Strike`, `Max Lot`, and `TV` / `TP` / `Broker` scrip columns
  - Full JSTT Scanner calculations on option contract OHLC candles
- **Auth & Deployment Modes**
  - Local mode with sidebar login for **Definedge (2-step OTP + WebSocket/REST LTP)** and **Upstox**
  - Client view mode auto-activated when `st.secrets` defines `UPSTOX_ACCESS_TOKEN` or `DEFINEDGE_API_TOKEN` + `DEFINEDGE_API_SECRET`

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Notes
- `data/token.json` and `NSE.json` are git-ignored; log in via **Definedge** or **Upstox** in the sidebar. `NSE.json` downloads automatically on first run.
- Intraday candle history is required for exact `Meter Line`, `JSTT Cloud`, `SM`, `CR`, and `BO` timestamps. When offline, the scanner gracefully displays Bhavcopy EOD `LTP` and `% CHG`.
