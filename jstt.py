"""JSTT Scanner v7.0 calculation engine ported from Pine Script v6 (JSTT-SM.txt)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

IST = timezone(timedelta(hours=5, minutes=30))

# Default indicator parameters matching JSTT-SM.txt
DEFAULT_RSI_PERIOD = 14
DEFAULT_MA_TYPE = "EMA"
DEFAULT_MA_RSI_PERIOD = 21
DEFAULT_MA_RSI_TYPE = "EMA"
DEFAULT_HTF_LEN_BASE = 21
DEFAULT_HTF_USE_DYNAMIC = True
DEFAULT_HTF_MANUAL_TF = "60"

# JSTT Cloud SMMA (Wilder RMA) lengths from JSTT-SM.txt
SMMA_FAST_LEN = 11
SMMA_SLOW_LEN = 21

# Supported timeframes in the web scanner
SCAN_TF_OPTIONS = ["2", "3", "5", "10", "15", "30", "60", "120", "240", "D"]
HTF_TF_OPTIONS = ["15", "30", "60", "120", "240", "1D", "1W", "1M"]
MA_TYPE_OPTIONS = ["EMA", "SMA", "WMA", "RMA"]
PERIOD_OPTIONS = ["PD", "PW", "PM"]
SORT_OPTIONS = [
    "Percentage",
    "Alphabetical",
    "Price",
    "Meter Line",
    "JSTT Cloud",
    "SM Time",
    "CR Time",
    "BO Time",
]

# All 15 stock groups from JSTT-SM.txt (typos cleaned: ADANIPORTS, BAJAJ-AUTO)
STOCK_GROUPS: Dict[str, List[str]] = {
    "High Alpha 1": [
        "ABB", "ADANIENT", "ADANIPORTS", "ALKEM", "ANGELONE", "AUROPHARMA",
        "BAJAJFINSV", "BHARTIARTL", "BOSCHLTD", "BSE", "CAMS", "COFORGE",
        "DMART", "HAL", "HDFCAMC", "INDIGO", "M&M", "MANKIND", "MPHASIS", "NAUKRI",
    ],
    "High Alpha 2": [
        "OFSS", "PAYTM", "POLICYBZR", "POLYCAB", "SIEMENS", "TATAELXSI",
        "TIINDIA", "TRENT", "ASTRAL", "BAJAJ-AUTO", "BDL", "DIXON",
        "EICHERMOT", "HEROMOTOCO", "KEI", "MAZDOCK", "MCX", "MUTHOOTFIN",
        "SUNPHARMA", "TVSMOTOR",
    ],
    "Banks": [
        "ICICIBANK", "AXISBANK", "SBIN", "HDFCBANK", "AUBANK", "INDUSINDBK",
        "INDIANB", "KOTAKBANK", "RBLBANK", "FEDERALBNK", "BANKBARODA",
        "UNIONBANK", "CANBK", "PNB", "IDFCFIRSTB", "BANKINDIA", "BANDHANBNK",
    ],
    "IT": [
        "COFORGE", "TECHM", "HCLTECH", "INFY", "WIPRO", "OFSS", "PERSISTENT",
        "LTM", "MPHASIS", "TCS", "POLICYBZR", "CAMS", "KPITTECH",
    ],
    "Auto": [
        "BOSCHLTD", "MARUTI", "BAJAJ-AUTO", "EICHERMOT", "HEROMOTOCO",
        "TVSMOTOR", "TIINDIA", "M&M", "BHARATFORG", "UNOMINDA", "SONACOMS",
        "EXIDEIND", "TMPV", "ASHOKLEY", "MOTHERSON", "FORCEMOT", "HYUNDAI",
    ],
    "Healthcare": [
        "APOLLOHOSP", "DIVISLAB", "ALKEM", "MANKIND", "LUPIN", "GLENMARK",
        "SUNPHARMA", "AUROPHARMA", "LAURUSLABS", "CIPLA", "DRREDDY",
        "ZYDUSLIFE", "TORNTPHARM", "MAXHEALTH", "FORTIS", "BIOCON",
    ],
    "Finance": [
        "CHOLAFIN", "BAJAJFINSV", "BAJFINANCE", "SBILIFE", "HDFCLIFE",
        "LICHSGFIN", "PFC", "SHRIRAMFIN", "BSE", "MUTHOOTFIN", "ICICIGI",
        "MFSL", "SBICARD", "RECLTD", "MCX", "NUVAMA", "CDSL", "LTF",
        "JIOFIN", "ABCAPITAL", "MANAPPURAM", "360ONE",
    ],
    "Realty": [
        "PHOENIXLTD", "GODREJPROP", "OBEROIRLTY", "LODHA", "PRESTIGE", "DLF",
    ],
    "Metal": [
        "APLAPOLLO", "JSWSTEEL", "JINDALSTEL", "HINDALCO", "VEDL",
        "ADANIENT", "HINDZINC", "NATIONALUM", "TATASTEEL", "SAIL",
    ],
    "Energy": [
        "POWERINDIA", "ABB", "GVT&D", "SIEMENS", "ADANIENSOL", "RELIANCE",
        "CGPOWER", "JSWENERGY", "COALINDIA", "BHEL", "ADANIGREEN", "OIL",
        "HINDPETRO", "TATAPOWER", "NTPC", "BPCL", "PETRONET", "ONGC",
        "ADANIPOWER", "GAIL", "SOLARINDS", "WAAREEENER",
    ],
    "PSE": [
        "BEL", "COALINDIA", "COCHINSHIP", "NBCC", "NHPC", "NTPC", "OIL",
        "ONGC", "POWERGRID", "HAL", "CONCOR", "BHEL", "IRFC", "RVNL",
        "IOC", "BDL", "IREDA",
    ],
    "FMCG": [
        "BRITANNIA", "COLPAL", "DABUR", "GODREJCP", "HINDUNILVR", "ITC",
        "MARICO", "NESTLEIND", "TATACONSUM", "UNITDSPR", "VBL", "RADICO",
        "PATANJALI",
    ],
    "Service": [
        "DMART", "BHARTIARTL", "ADANIPORTS", "NAUKRI", "INDIGO", "INDHOTEL",
        "ETERNAL", "SWIGGY",
    ],
    "Infra": [
        "GRASIM", "MAZDOCK", "DALBHARAT", "UPL", "ULTRACEMCO", "SHREECEM",
        "PIIND", "AMBUJACEM", "LT", "CUMMINSIND", "ADANIPORTS", "INDUSTOWER",
        "POLYCAB",
    ],
    "Consumer Durables": [
        "DIXON", "AMBER", "TITAN", "HAVELLS", "VOLTAS", "BLUESTARCO",
        "PGEL", "KALYANKJIL", "CROMPTON", "PAGEIND", "KEI", "KAYNES",
        "SUPREMEIND", "TRENT", "ASIANPAINT", "ASTRAL", "PIDILITIND", "SRF",
    ],
}

# All 13 NSE Sector Indices from JSTT-SM.txt + alias mappings for Upstox NSE.json
SECTOR_INDICES: List[Dict[str, Any]] = [
    {"display": "BANKNIFTY", "aliases": ["BANKNIFTY", "NIFTY BANK"]},
    {"display": "CNXIT", "aliases": ["NIFTY IT", "CNXIT"]},
    {"display": "CNXAUTO", "aliases": ["NIFTY AUTO", "CNXAUTO"]},
    {"display": "NIFTY_HEALTHCARE", "aliases": ["NIFTY HEALTHCARE", "NIFTY HEALTHCARE INDEX"]},
    {"display": "CNXFINANCE", "aliases": ["FINNIFTY", "NIFTY FIN SERVICE", "CNXFINANCE"]},
    {"display": "CNXREALTY", "aliases": ["NIFTY REALTY", "CNXREALTY"]},
    {"display": "CNXMETAL", "aliases": ["NIFTY METAL", "CNXMETAL"]},
    {"display": "CNXENERGY", "aliases": ["NIFTY ENERGY", "CNXENERGY"]},
    {"display": "CNXINFRA", "aliases": ["NIFTY INFRA", "CNXINFRA"]},
    {"display": "CNXSERVICE", "aliases": ["NIFTY SERV SECTOR", "CNXSERVICE"]},
    {"display": "NIFTY_CONSR_DURBL", "aliases": ["NIFTY CONSR DURBL", "NIFTY CONSR DURABLES"]},
    {"display": "CNXFMCG", "aliases": ["NIFTY FMCG", "CNXFMCG"]},
    {"display": "CNXPSE", "aliases": ["NIFTY PSE", "CNXPSE"]},
]

BENCHMARK_ALIASES: List[str] = ["NIFTY", "NIFTY 50", "NIFTY50"]

SYMBOL_ALIASES: Dict[str, List[str]] = {
    "BAJAJ-AUTO": ["BAJAJ-AUTO", "BAJAJ_AUTO"],
    "BAJAJ_AUTO": ["BAJAJ-AUTO", "BAJAJ_AUTO"],
    "LTM": ["LTM", "LTIM"],
    "TMPV": ["TMPV", "TATAMOTORS"],
    "ETERNAL": ["ETERNAL", "ZOMATO"],
    "GVT&D": ["GVT&D", "GET&D"],
    "M&M": ["M&M"],
}

SIG_LABEL_MAP = {
    1: "Up",
    -1: "Down",
    2: "Zone",
    0: "► Inside",
}


# =====================================================================
# HTFSMA HELPERS (Exact port from JSTT-SM.txt)
# =====================================================================
def normalize_tf_key(tf: str) -> str:
    t = str(tf).strip().upper()
    if t == "D":
        return "1D"
    if t == "W":
        return "1W"
    if t == "M":
        return "1M"
    return t


def get_higher_timeframe(tf: str) -> Optional[str]:
    """Exact port of f_getHigherTimeframe(tf) from JSTT-SM.txt."""
    k = normalize_tf_key(tf)
    mapping = {
        "1": "3",
        "2": "5",
        "3": "15",
        "5": "15",
        "10": "30",
        "15": "60",
        "30": "120",
        "60": "240",
        "120": "1D",
        "180": "1D",
        "240": "1D",
        "1D": "1W",
        "1W": "1M",
        "1M": "3M",
        "3M": "6M",
        "12M": "12M",
    }
    return mapping.get(k)


def timeframe_in_seconds(tf: str) -> int:
    """Equivalent to TradingView timeframe.in_seconds(tf)."""
    k = normalize_tf_key(tf)
    table = {
        "1": 60,
        "2": 120,
        "3": 180,
        "5": 300,
        "10": 600,
        "15": 900,
        "30": 1800,
        "60": 3600,
        "120": 7200,
        "180": 10800,
        "240": 14400,
        "1D": 86400,
        "1W": 604800,
        "1M": 2628000,
        "3M": 7884000,
        "6M": 15768000,
        "12M": 31536000,
    }
    if k in table:
        return table[k]
    if k.isdigit():
        return int(k) * 60
    return 86400


def compute_htfsma_length(
    current_tf: str,
    htf_len_base: int = DEFAULT_HTF_LEN_BASE,
    htf_use_dynamic: bool = DEFAULT_HTF_USE_DYNAMIC,
    htf_manual_tf: str = DEFAULT_HTF_MANUAL_TF,
) -> Tuple[Optional[int], str]:
    """Compute (candles, target_tf) matching JSTT-SM.txt noZigZag()."""
    dyn_tf = get_higher_timeframe(current_tf)
    target_tf = (dyn_tf if dyn_tf else normalize_tf_key(current_tf)) if htf_use_dynamic else normalize_tf_key(htf_manual_tf)
    target_s = timeframe_in_seconds(target_tf)
    current_s = timeframe_in_seconds(current_tf)
    if current_s <= 0 or target_s < current_s:
        return None, target_tf
    q = target_s / float(current_s)
    if q * htf_len_base >= 5000:
        return None, target_tf
    candles = max(1, int(q * htf_len_base))
    return candles, target_tf


# =====================================================================
# PINE SCRIPT v6 MOVING AVERAGES & RSI (Exact TradingView math)
# =====================================================================
def compute_sma(values: np.ndarray, length: int) -> np.ndarray:
    """Rolling SMA matching Pine ta.sma / sma_custom (NaN until length valid bars)."""
    n = len(values)
    if n == 0 or length <= 0:
        return np.full(n, np.nan, dtype=float)
    return pd.Series(values, dtype=float).rolling(window=length, min_periods=length).mean().to_numpy()


def compute_rma(values: np.ndarray, length: int) -> np.ndarray:
    """TradingView ta.rma (Wilder's moving average, SMA-seeded skipping leading NaNs)."""
    n = len(values)
    out = np.full(n, np.nan, dtype=float)
    if n < length or length <= 0:
        return out

    alpha = 1.0 / float(length)
    valid = ~np.isnan(values)
    run = 0
    seed_idx = -1
    for i in range(n):
        if valid[i]:
            run += 1
            if run == length:
                seed_idx = i
                break
        else:
            run = 0

    if seed_idx == -1:
        return out

    out[seed_idx] = float(np.mean(values[seed_idx - length + 1 : seed_idx + 1]))
    for i in range(seed_idx + 1, n):
        v = values[i]
        out[i] = out[i - 1] if np.isnan(v) else alpha * v + (1.0 - alpha) * out[i - 1]
    return out


def compute_ema(values: np.ndarray, length: int) -> np.ndarray:
    """TradingView ta.ema (SMA-seeded skipping leading NaNs)."""
    n = len(values)
    out = np.full(n, np.nan, dtype=float)
    if n < length or length <= 0:
        return out

    alpha = 2.0 / (float(length) + 1.0)
    valid = ~np.isnan(values)
    run = 0
    seed_idx = -1
    for i in range(n):
        if valid[i]:
            run += 1
            if run == length:
                seed_idx = i
                break
        else:
            run = 0

    if seed_idx == -1:
        return out

    out[seed_idx] = float(np.mean(values[seed_idx - length + 1 : seed_idx + 1]))
    for i in range(seed_idx + 1, n):
        v = values[i]
        out[i] = out[i - 1] if np.isnan(v) else alpha * v + (1.0 - alpha) * out[i - 1]
    return out


def compute_wma(values: np.ndarray, length: int) -> np.ndarray:
    """TradingView ta.wma."""
    n = len(values)
    out = np.full(n, np.nan, dtype=float)
    if n < length or length <= 0:
        return out
    weights = np.arange(1, length + 1, dtype=float)
    w_sum = weights.sum()
    for i in range(length - 1, n):
        window = values[i - length + 1 : i + 1]
        if not np.any(np.isnan(window)):
            out[i] = float(np.dot(window, weights) / w_sum)
    return out


def compute_ma(values: np.ndarray, length: int, ma_type: str = "EMA") -> np.ndarray:
    """Exact port of f_ma(src, len, type)."""
    t = str(ma_type).upper().strip()
    if t == "SMA":
        return compute_sma(values, length)
    if t == "WMA":
        return compute_wma(values, length)
    if t == "RMA":
        return compute_rma(values, length)
    return compute_ema(values, length)


def compute_rsi(src: np.ndarray, length: int = DEFAULT_RSI_PERIOD) -> np.ndarray:
    """TradingView ta.rsi(src, length), safely handling leading NaNs."""
    n = len(src)
    out = np.full(n, np.nan, dtype=float)
    if n <= length or length <= 0:
        return out

    delta = np.full(n, np.nan, dtype=float)
    delta[1:] = src[1:] - src[:-1]
    gain = np.where(np.isnan(delta), np.nan, np.maximum(delta, 0.0))
    loss = np.where(np.isnan(delta), np.nan, np.maximum(-delta, 0.0))

    avg_gain = compute_rma(gain, length)
    avg_loss = compute_rma(loss, length)

    for i in range(n):
        ag = avg_gain[i]
        al = avg_loss[i]
        if np.isnan(ag) or np.isnan(al):
            continue
        if al == 0.0:
            out[i] = 100.0 if ag > 0.0 else 50.0
        else:
            out[i] = 100.0 - (100.0 / (1.0 + ag / al))
    return out


# =====================================================================
# CANDLE & TIME HELPERS
# =====================================================================
def _normalize_candles(df_candles: pd.DataFrame) -> pd.DataFrame:
    """Normalize candle DataFrame to sorted IST columns: timestamp, open, high, low, close, volume."""
    cols = ["timestamp", "open", "high", "low", "close", "volume"]
    if df_candles is None or df_candles.empty:
        return pd.DataFrame(columns=cols)
    df = df_candles.copy()
    ts = pd.to_datetime(df["timestamp"])
    if ts.dt.tz is None:
        ts = ts.dt.tz_localize(IST)
    else:
        ts = ts.dt.tz_convert(IST)
    df["timestamp"] = ts
    for col in ("open", "high", "low", "close"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if "volume" in df.columns:
        df["volume"] = pd.to_numeric(df["volume"], errors="coerce").fillna(0.0)
    else:
        df["volume"] = 0.0
    df = df.dropna(subset=["timestamp", "open", "high", "low", "close"])
    df = df.sort_values("timestamp").drop_duplicates(subset=["timestamp"], keep="last").reset_index(drop=True)
    return df[cols]


def _period_key(dt: datetime, mode: str) -> Tuple[int, ...]:
    if mode == "PW":
        iso = dt.isocalendar()
        return (iso[0], iso[1])
    if mode == "PM":
        return (dt.year, dt.month)
    return (dt.year, dt.month, dt.day)


def _is_market_hours_ist(now_dt: datetime) -> bool:
    if now_dt.weekday() >= 5:
        return False
    hm = (now_dt.hour, now_dt.minute)
    return (9, 15) <= hm <= (15, 30)


def format_jstt_time(ts_ms: int, ref_date_key: Tuple[int, int, int]) -> str:
    """Exact port of f_format_time(t) from JSTT-SM.txt (IST, H:MM or D/M H:MM)."""
    if not ts_ms or ts_ms <= 0:
        return ""
    dt = datetime.fromtimestamp(ts_ms / 1000.0, tz=IST)
    d_key = (dt.year, dt.month, dt.day)
    is_today = d_key == ref_date_key
    time_part = f"{dt.hour}:{dt.minute:02d}"
    date_part = "" if is_today else f"{dt.day}/{dt.month} "
    return f"{date_part}{time_part}"


def is_recent_sm_timestamp(ts_ms: int, ref_ms: int, back_days: int) -> bool:
    """Exact port of JSTT-SM.txt yellow highlight: back_days == 0 and (timenow - t) <= 1800000 (30m)."""
    if back_days != 0 or not ts_ms or ts_ms <= 0:
        return False
    diff = ref_ms - ts_ms
    return 0 <= diff <= 1800000


# =====================================================================
# CORE JSTT ENGINE (Exact port of f_jstt_data)
# =====================================================================
def analyze_symbol_from_candles(
    symbol: str,
    df_candles: pd.DataFrame,
    scan_tf: str = "60",
    bo_period: str = "PD",
    bo_candle_size: float = 0.33,
    back_days: int = 0,
    htf_back_days: int = 0,
    filter_extremes: bool = False,
    filter_extremes1: int = 80,
    filter_extremes2: int = 20,
    rsi_period: int = DEFAULT_RSI_PERIOD,
    ma_type: str = DEFAULT_MA_TYPE,
    ma_rsi_period: int = DEFAULT_MA_RSI_PERIOD,
    ma_rsi_type: str = DEFAULT_MA_RSI_TYPE,
    htf_len_base: int = DEFAULT_HTF_LEN_BASE,
    htf_use_dynamic: bool = DEFAULT_HTF_USE_DYNAMIC,
    htf_manual_tf: str = DEFAULT_HTF_MANUAL_TF,
    smma_fast_len: int = SMMA_FAST_LEN,
    smma_slow_len: int = SMMA_SLOW_LEN,
    live_ltp: Optional[float] = None,
    chart_max_bars: int = 0,
    chart_out: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run full JSTT Scanner v7.0 engine across an ordered OHLCV candle DataFrame."""
    df = _normalize_candles(df_candles)
    if df.empty:
        return {"Symbol": symbol, "HasData": False}

    n = len(df)
    ts_list = [t.to_pydatetime() for t in df["timestamp"]]
    o_arr = df["open"].to_numpy(dtype=float).copy()
    h_arr = df["high"].to_numpy(dtype=float).copy()
    l_arr = df["low"].to_numpy(dtype=float).copy()
    c_arr = df["close"].to_numpy(dtype=float).copy()

    now_ist = datetime.now(IST)
    now_ms = int(now_ist.timestamp() * 1000)
    is_live_session = bool(live_ltp is not None and live_ltp > 0 and _is_market_hours_ist(now_ist))

    # Sync the current forming bar with live LTP before computing indicators
    if is_live_session:
        lp = float(live_ltp)
        c_arr[-1] = lp
        if lp > h_arr[-1]:
            h_arr[-1] = lp
        if lp < l_arr[-1]:
            l_arr[-1] = lp

    # Strength Meter (MA Price -> RSI -> MA of RSI)
    ma_price = compute_ma(c_arr, int(rsi_period), ma_type)
    jstt_strength = compute_rsi(ma_price, int(rsi_period))
    jstt_meter = compute_ma(jstt_strength, int(ma_rsi_period), ma_rsi_type)

    # JSTT Cloud (SMMA fast, SMMA slow)
    smma_fast = compute_rma(c_arr, max(1, int(smma_fast_len)))
    smma_slow = compute_rma(c_arr, max(1, int(smma_slow_len)))

    # HTFSMA (noZigZag dynamic/manual HTF SMA)
    htf_candles, target_htf = compute_htfsma_length(
        scan_tf,
        htf_len_base=int(htf_len_base),
        htf_use_dynamic=bool(htf_use_dynamic),
        htf_manual_tf=str(htf_manual_tf),
    )
    htfsma_arr = compute_sma(c_arr, htf_candles) if htf_candles is not None else np.full(n, np.nan, dtype=float)

    # 10-day rolling history arrays (0..9 matching JSTT-SM.txt)
    max_hist = 10
    hist_cross = [0] * max_hist
    hist_cross_dir = [0] * max_hist
    hist_str_state = [0] * max_hist
    hist_htf_cross = [0] * max_hist
    hist_htf_cross_dir = [0] * max_hist

    prev_day_close = np.nan
    last_day_key: Optional[Tuple[int, int, int]] = None

    # BO period state (PD / PW / PM)
    pd_h = np.nan
    pd_l = np.nan
    cur_h = np.nan
    cur_l = np.nan
    last_bo_key: Optional[Tuple[int, ...]] = None
    bo_time_ms = 0
    bo_dir = 0

    prev_close = np.nan
    last_ts_ms = 0
    ref_date_key = (ts_list[-1].year, ts_list[-1].month, ts_list[-1].day)

    for i in range(n):
        dt = ts_list[i]
        ts_ms = int(dt.timestamp() * 1000)
        o, h, l, c = o_arr[i], h_arr[i], l_arr[i], c_arr[i]

        d_key = (dt.year, dt.month, dt.day)
        is_new_day = last_day_key is not None and d_key != last_day_key
        if is_new_day:
            prev_day_close = prev_close
            hist_cross.insert(0, 0)
            hist_cross.pop()
            hist_cross_dir.insert(0, 0)
            hist_cross_dir.pop()
            hist_str_state.insert(0, 0)
            hist_str_state.pop()
            hist_htf_cross.insert(0, 0)
            hist_htf_cross.pop()
            hist_htf_cross_dir.insert(0, 0)
            hist_htf_cross_dir.pop()
        last_day_key = d_key

        # Breakout tracking (PD / PW / PM)
        b_key = _period_key(dt, bo_period)
        is_new_period = last_bo_key is not None and b_key != last_bo_key
        if is_new_period:
            pd_h = cur_h
            pd_l = cur_l
            cur_h = h
            cur_l = l
            bo_time_ms = 0
            bo_dir = 0
        else:
            cur_h = h if np.isnan(cur_h) else max(cur_h, h)
            cur_l = l if np.isnan(cur_l) else min(cur_l, l)
        last_bo_key = b_key

        c_size_pct = (abs(c - o) / o) * 100.0 if o != 0 else 0.0
        if not np.isnan(prev_close) and not np.isnan(pd_h) and not np.isnan(pd_l):
            cross_up_bo = c > pd_h and prev_close <= pd_h
            cross_dn_bo = c < pd_l and prev_close >= pd_l
            if cross_up_bo and c_size_pct >= bo_candle_size:
                bo_time_ms = ts_ms
                bo_dir = 1
            elif cross_dn_bo and c_size_pct >= bo_candle_size:
                bo_time_ms = ts_ms
                bo_dir = -1

        # HTF Cloud Crossover: ta.crossover/crossunder(smma_fast, HTFSMA_ma)
        if i > 0:
            sf_cur, sf_prv = smma_fast[i], smma_fast[i - 1]
            ht_cur, ht_prv = htfsma_arr[i], htfsma_arr[i - 1]
            if not (np.isnan(sf_cur) or np.isnan(sf_prv) or np.isnan(ht_cur) or np.isnan(ht_prv)):
                htf_cross_up = sf_cur > ht_cur and sf_prv <= ht_prv
                htf_cross_dn = sf_cur < ht_cur and sf_prv >= ht_prv
                if htf_cross_up or htf_cross_dn:
                    hist_htf_cross[0] = ts_ms
                    hist_htf_cross_dir[0] = 1 if htf_cross_up else -1

        # Strength Meter Crossover: ta.crossover/crossunder(jsttStrength, jsttMeter)
        str_cur = jstt_strength[i]
        mtr_cur = jstt_meter[i]
        if i > 0:
            str_prv = jstt_strength[i - 1]
            mtr_prv = jstt_meter[i - 1]
            if not (np.isnan(str_cur) or np.isnan(str_prv) or np.isnan(mtr_cur) or np.isnan(mtr_prv)):
                sm_up = str_cur > mtr_cur and str_prv <= mtr_prv
                sm_dn = str_cur < mtr_cur and str_prv >= mtr_prv
                is_cross = sm_up or sm_dn
                is_extreme = (str_cur >= filter_extremes1) or (str_cur <= filter_extremes2)
                valid_cross = (is_cross and is_extreme) if filter_extremes else is_cross
                if valid_cross:
                    hist_cross[0] = ts_ms
                    hist_cross_dir[0] = 1 if sm_up else -1

        if not (np.isnan(str_cur) or np.isnan(mtr_cur)):
            hist_str_state[0] = 1 if str_cur > mtr_cur else -1

        prev_close = c
        last_ts_ms = ts_ms

    # Latest bar cloud / sig / meter / LTP
    last_c = float(c_arr[-1])
    if live_ltp is not None and live_ltp > 0:
        last_c = float(live_ltp)

    pct_chg = (
        (last_c - prev_day_close) / prev_day_close * 100.0
        if (not np.isnan(prev_day_close) and prev_day_close != 0)
        else 0.0
    )

    sf_last = smma_fast[-1]
    ss_last = smma_slow[-1]
    ht_last = htfsma_arr[-1]
    str_last = jstt_strength[-1]
    mtr_last = jstt_meter[-1]

    if np.isnan(sf_last) or np.isnan(ss_last):
        cloud_dir = 0
        sig: Optional[int] = None
        sig_text = "N/A"
    else:
        cloud_dir = 1 if sf_last > ss_last else -1
        smma_top = max(sf_last, ss_last)
        smma_bot = min(sf_last, ss_last)
        if np.isnan(ht_last):
            # HTFSMA unavailable (insufficient history for requested HTF window)
            if last_c <= smma_top and last_c >= smma_bot:
                sig = 0
                sig_text = SIG_LABEL_MAP[0]
            else:
                sig = None
                sig_text = "N/A"
        else:
            if last_c > smma_top and last_c > ht_last:
                sig = 1
            elif last_c < smma_bot and last_c < ht_last:
                sig = -1
            elif (last_c < smma_bot and last_c > ht_last) or (last_c > smma_top and last_c < ht_last):
                sig = 2
            else:
                sig = 0
            sig_text = SIG_LABEL_MAP[sig]

    safe_bd = max(0, min(int(back_days), max_hist - 1))
    safe_htf_bd = max(0, min(int(htf_back_days), max_hist - 1))

    sm_time_ms = int(hist_cross[safe_bd])
    sm_dir = int(hist_cross_dir[safe_bd])
    sm_state = int(hist_str_state[safe_bd])

    cr_time_ms = int(hist_htf_cross[safe_htf_bd])
    cr_dir = int(hist_htf_cross_dir[safe_htf_bd])

    sm_str = format_jstt_time(sm_time_ms, ref_date_key)
    cr_str = format_jstt_time(cr_time_ms, ref_date_key)
    bo_str = format_jstt_time(bo_time_ms, ref_date_key)

    ref_ms = max(last_ts_ms, now_ms) if is_live_session else last_ts_ms
    sm_recent = is_recent_sm_timestamp(sm_time_ms, ref_ms, safe_bd)

    if chart_out is not None and chart_max_bars > 0:
        tf_norm = normalize_tf_key(scan_tf)
        tf_lbl = f"{tf_norm}m" if tf_norm.isdigit() else tf_norm
        htf_norm = normalize_tf_key(target_htf) if target_htf else ""
        htf_lbl = f"{htf_norm}m" if htf_norm.isdigit() else htf_norm
        start_i = max(0, n - int(chart_max_bars))

        def _r2(v: float) -> Optional[float]:
            return None if np.isnan(v) else round(float(v), 2)

        chart_out.clear()
        chart_out.update({
            "tf": tf_lbl,
            "tf_s": int(timeframe_in_seconds(scan_tf)),
            "htf": htf_lbl,
            "htf_len": int(htf_candles) if htf_candles is not None else 0,
            "sf_len": max(1, int(smma_fast_len)),
            "ss_len": max(1, int(smma_slow_len)),
            "bars": [
                [
                    int(ts_list[j].timestamp() * 1000),
                    round(float(o_arr[j]), 2),
                    round(float(h_arr[j]), 2),
                    round(float(l_arr[j]), 2),
                    round(float(c_arr[j]), 2),
                    _r2(smma_fast[j]),
                    _r2(smma_slow[j]),
                    _r2(htfsma_arr[j]),
                    _r2(jstt_strength[j]),
                    _r2(jstt_meter[j]),
                ]
                for j in range(start_i, n)
            ],
        })

    return {
        "Symbol": symbol,
        "HasData": True,
        "LTP": round(last_c, 2),
        "% CHG": round(float(pct_chg), 2),
        "Meter": round(float(mtr_last), 2) if not np.isnan(mtr_last) else np.nan,
        "Strength": round(float(str_last), 2) if not np.isnan(str_last) else np.nan,
        "JSTT Cloud": sig_text,
        "sig": -99 if sig is None else int(sig),
        "cloud_dir": int(cloud_dir),
        "SM": sm_str,
        "sm_time_ms": sm_time_ms,
        "sm_dir": sm_dir,
        "sm_state": sm_state,
        "sm_recent": sm_recent,
        "CR": cr_str,
        "cr_time_ms": cr_time_ms,
        "cr_dir": cr_dir,
        "BO": bo_str,
        "bo_time_ms": int(bo_time_ms),
        "bo_dir": int(bo_dir),
        "BO High": round(float(pd_h), 2) if not np.isnan(pd_h) else np.nan,
        "BO Low": round(float(pd_l), 2) if not np.isnan(pd_l) else np.nan,
        "HTF": target_htf,
        "HTFSMA": round(float(ht_last), 2) if not np.isnan(ht_last) else np.nan,
        "SMMA Fast": round(float(sf_last), 2) if not np.isnan(sf_last) else np.nan,
        "SMMA Slow": round(float(ss_last), 2) if not np.isnan(ss_last) else np.nan,
        "Bars": int(n),
    }


def analyze_symbol_from_ohlc(
    symbol: str,
    ltp: float,
    prev_day_close: Optional[float] = None,
    bo_prev_h: Optional[float] = None,
    bo_prev_l: Optional[float] = None,
) -> Dict[str, Any]:
    """Lightweight Bhavcopy EOD fallback when no candle history is available."""
    price = float(ltp) if (ltp is not None and not pd.isna(ltp) and ltp > 0) else 0.0
    if price <= 0:
        return {"Symbol": symbol, "HasData": False}
    pdc = (
        float(prev_day_close)
        if (prev_day_close is not None and not pd.isna(prev_day_close) and prev_day_close > 0)
        else price
    )
    pct_chg = (price - pdc) / pdc * 100.0 if pdc != 0 else 0.0
    return {
        "Symbol": symbol,
        "HasData": True,
        "LTP": round(price, 2),
        "% CHG": round(pct_chg, 2),
        "Meter": np.nan,
        "Strength": np.nan,
        "JSTT Cloud": "N/A",
        "sig": -99,
        "cloud_dir": 0,
        "SM": "",
        "sm_time_ms": 0,
        "sm_dir": 0,
        "sm_state": 0,
        "sm_recent": False,
        "CR": "",
        "cr_time_ms": 0,
        "cr_dir": 0,
        "BO": "",
        "bo_time_ms": 0,
        "bo_dir": 0,
        "BO High": round(float(bo_prev_h), 2) if (bo_prev_h is not None and not pd.isna(bo_prev_h)) else np.nan,
        "BO Low": round(float(bo_prev_l), 2) if (bo_prev_l is not None and not pd.isna(bo_prev_l)) else np.nan,
        "HTF": "",
        "HTFSMA": np.nan,
        "SMMA Fast": np.nan,
        "SMMA Slow": np.nan,
        "Bars": 0,
    }


def sort_scanner_df(df: pd.DataFrame, sort_sel: str) -> pd.DataFrame:
    """Sort scanner DataFrame matching all 8 JSTT-SM.txt sort options."""
    if df.empty:
        return df

    if sort_sel == "Alphabetical":
        return df.sort_values(by=["Symbol"], ascending=[True]).reset_index(drop=True)
    if sort_sel == "Price":
        return df.sort_values(by=["LTP", "Symbol"], ascending=[False, True]).reset_index(drop=True)
    if sort_sel == "Percentage":
        return df.sort_values(by=["% CHG", "Symbol"], ascending=[False, True]).reset_index(drop=True)
    if sort_sel == "Meter Line":
        return df.sort_values(by=["Meter", "Symbol"], ascending=[False, True], na_position="last").reset_index(drop=True)
    if sort_sel == "JSTT Cloud":
        return df.sort_values(by=["sig", "% CHG", "Symbol"], ascending=[False, False, True]).reset_index(drop=True)
    if sort_sel in ("SM Time", "CR Time", "BO Time"):
        ms_col = {"SM Time": "sm_time_ms", "CR Time": "cr_time_ms", "BO Time": "bo_time_ms"}[sort_sel]
        tmp = df.copy()
        tmp["_has_ts"] = (tmp[ms_col] > 0).astype(int)
        tmp = tmp.sort_values(by=["_has_ts", ms_col, "Symbol"], ascending=[False, False, True])
        return tmp.drop(columns=["_has_ts"]).reset_index(drop=True)

    return df.sort_values(by=["% CHG", "Symbol"], ascending=[False, True]).reset_index(drop=True)
