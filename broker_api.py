"""Definedge and Upstox authentication, LTP (WebSocket + REST), and OHLCV candle fetchers for JSTT Scanner."""

from __future__ import annotations

import concurrent.futures
import hashlib
import io
import json
import time
from datetime import datetime, timedelta, timezone
from typing import Dict, Iterable, List, Optional, Set, Tuple
from urllib.parse import quote

import pandas as pd
import requests
from requests.adapters import HTTPAdapter

IST = timezone(timedelta(hours=5, minutes=30))


# =====================================================================
# DEFINEDGE 2-STEP OTP AUTH
# =====================================================================
def login_definedge_step1(api_token: str, api_secret: str) -> Tuple[Optional[str], str]:
    try:
        api_token = str(api_token).strip()
        api_secret = str(api_secret).strip()
        url = f"https://signin.definedgesecurities.com/auth/realms/debroking/dsbpkc/login/{api_token}"
        res = requests.get(url, headers={"api_secret": api_secret}, timeout=10)
        if res.status_code != 200:
            return None, f"Definedge Login Step 1 Failed ({res.status_code}): {res.text}"
        data = res.json()
        if data.get("status") == "ERROR":
            return None, f"Definedge Login Step 1 Error: {data.get('message', res.text)}"
        otp_token = data.get("otp_token")
        if otp_token:
            return otp_token, "OTP Sent Successfully."
        return None, f"Login failed: No otp_token received. Response: {res.text}"
    except Exception as e:
        return None, f"Definedge Step 1 Exception: {e}"


def login_definedge_step2(
    api_token: str, api_secret: str, otp_token: str, manual_otp: str
) -> Tuple[Optional[Dict[str, str]], str]:
    try:
        api_secret = str(api_secret).strip()
        otp_token = str(otp_token).strip()
        otp = str(manual_otp).strip()
        url = "https://signin.definedgesecurities.com/auth/realms/debroking/dsbpkc/token"
        ac = hashlib.sha256(f"{otp_token}{otp}{api_secret}".encode("utf-8")).hexdigest()
        res = requests.post(url, json={"otp_token": otp_token, "otp": otp, "ac": ac}, timeout=10)
        if res.status_code != 200:
            return None, f"Definedge Login Step 2 Failed ({res.status_code}): {res.text}"
        data = res.json()
        if data.get("status") == "ERROR":
            return None, f"Definedge Login Step 2 Error: {data.get('message', res.text)}"
        api_session_key = data.get("api_session_key")
        if api_session_key:
            return {
                "api_session_key": api_session_key,
                "uid": data.get("uid", ""),
                "actid": data.get("actid", ""),
                "susertoken": data.get("susertoken", ""),
            }, "Success"
        return None, f"No api_session_key returned. Response: {res.text}"
    except Exception as e:
        return None, f"Definedge Step 2 Exception: {e}"


# =====================================================================
# LTP SNAPSHOT (Upstox REST + Definedge WebSocket/REST fallback)
# =====================================================================
def _normalize_definedge_key(k: str) -> str:
    if "|" in k:
        exch_str, token_str = k.split("|", 1)
        if exch_str in ("NSE_FO", "NFO"):
            return f"NFO|{token_str}"
        return f"NSE|{token_str}"
    return f"NSE|{k}"


def fetch_ltp_definedge_ws(
    definedge_keys: Iterable[str], ws_creds: Optional[Dict[str, str]]
) -> Tuple[Dict[str, float], Set[str]]:
    if not ws_creds:
        return {}, set()
    uid = str(ws_creds.get("uid", "")).strip()
    actid = str(ws_creds.get("actid", "")).strip()
    susertoken = str(ws_creds.get("susertoken", "")).strip()
    if not (uid and actid and susertoken):
        return {}, set()

    try:
        from websockets.sync.client import connect as ws_connect
    except ImportError:
        return {}, set()

    ws_to_orig = {_normalize_definedge_key(k): k for k in definedge_keys if k}
    if not ws_to_orig:
        return {}, set()

    results: Dict[str, float] = {}
    acked: Set[str] = set()
    ws_url = "wss://trade.definedgesecurities.com/NorenWSTRTP/"

    try:
        with ws_connect(ws_url, open_timeout=5, close_timeout=2) as ws:
            ws.send(json.dumps({
                "t": "c",
                "uid": uid,
                "actid": actid,
                "source": "TRTP",
                "susertoken": susertoken,
            }))
            ck_msg = json.loads(ws.recv(timeout=5))
            if ck_msg.get("t") != "ck" or ck_msg.get("s") != "OK":
                return {}, set()

            ws_keys = list(ws_to_orig.keys())
            for i in range(0, len(ws_keys), 100):
                ws.send(json.dumps({"t": "t", "k": "#".join(ws_keys[i : i + 100])}))

            deadline = time.monotonic() + 5.0
            while len(acked) < len(ws_to_orig) and time.monotonic() < deadline:
                rem = max(0.05, min(0.5, deadline - time.monotonic()))
                try:
                    raw_msg = ws.recv(timeout=rem)
                except TimeoutError:
                    if acked:
                        break
                    continue

                msg = json.loads(raw_msg)
                if msg.get("t") in ("tk", "tf"):
                    exch = msg.get("e", "")
                    tk = str(msg.get("tk", ""))
                    orig_key = ws_to_orig.get(f"{exch}|{tk}")
                    if orig_key:
                        acked.add(orig_key)
                        for price_field in ("lp", "ltp"):
                            raw_price = msg.get(price_field)
                            if raw_price is not None:
                                try:
                                    price = float(raw_price)
                                    if price > 0:
                                        results[orig_key] = price
                                    break
                                except (TypeError, ValueError):
                                    pass
    except Exception:
        pass

    return results, acked


def fetch_ltp(
    instrument_keys: List[str],
    access_token: str,
    provider: str = "Definedge",
    ws_creds: Optional[Dict[str, str]] = None,
) -> Dict[str, float]:
    """Fetch LTP snapshot using Upstox batch REST or Definedge WebSocket + REST fallback."""
    if not access_token or not instrument_keys:
        return {}

    unique_keys = [k for k in dict.fromkeys(instrument_keys) if k]
    results: Dict[str, float] = {}

    if provider == "Upstox":
        url = "https://api.upstox.com/v2/market-quote/ltp"
        headers = {"Accept": "application/json", "Authorization": f"Bearer {access_token}"}
        for i in range(0, len(unique_keys), 500):
            chunk = unique_keys[i : i + 500]
            try:
                res = requests.get(url, headers=headers, params={"instrument_key": ",".join(chunk)}, timeout=8)
                if res.status_code == 200:
                    data = res.json()
                    if data.get("status") == "success":
                        for k, v in data.get("data", {}).items():
                            price = float(v.get("last_price", 0.0) or 0.0)
                            if price > 0:
                                results[k.replace(":", "|")] = price
                                token = v.get("instrument_token")
                                if token:
                                    results[token.replace(":", "|")] = price
            except Exception:
                pass
        return results

    results, acked = fetch_ltp_definedge_ws(unique_keys, ws_creds)
    remaining = [k for k in unique_keys if k not in acked]
    if not remaining:
        return results

    url_base = "https://integrate.definedgesecurities.com/dart/v1/quotes"
    session = requests.Session()
    adapter = HTTPAdapter(pool_connections=25, pool_maxsize=25)
    session.mount("https://", adapter)
    session.headers.update({"Authorization": access_token, "Content-Type": "application/json"})

    def _fetch_one(k: str) -> Tuple[str, float]:
        try:
            norm = _normalize_definedge_key(k)
            exch, token_str = norm.split("|", 1)
            res = session.get(f"{url_base}/{exch}/{token_str}", timeout=5)
            if res.status_code == 200:
                data = res.json()
                if isinstance(data, dict) and data.get("status") == "ERROR":
                    return k, 0.0

                def _find_price(obj):
                    if isinstance(obj, dict):
                        for ko, vo in obj.items():
                            if str(ko).lower() in ("ltp", "lp", "last_price", "lastprice", "lasttradedprice"):
                                try:
                                    return float(vo)
                                except (TypeError, ValueError):
                                    pass
                        for vo in obj.values():
                            p = _find_price(vo)
                            if p:
                                return p
                    return None

                p = _find_price(data)
                if p and p > 0:
                    return k, p
        except Exception:
            pass
        return k, 0.0

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=25) as executor:
            for k, p in executor.map(_fetch_one, remaining):
                if p > 0:
                    results[k] = p
    finally:
        session.close()

    return results


# =====================================================================
# OHLCV CANDLE FETCHING & RESAMPLING
# =====================================================================
def resample_ohlcv(df: pd.DataFrame, target_tf: str) -> pd.DataFrame:
    """Resample IST OHLCV candles aligned to 09:15 IST session open."""
    cols = ["timestamp", "open", "high", "low", "close", "volume"]
    if df is None or df.empty:
        return pd.DataFrame(columns=cols)

    out = df.copy()
    if "volume" not in out.columns:
        out["volume"] = 0.0
    out["volume"] = pd.to_numeric(out["volume"], errors="coerce").fillna(0.0)
    ts = pd.to_datetime(out["timestamp"])
    if ts.dt.tz is None:
        ts = ts.dt.tz_localize(IST)
    else:
        ts = ts.dt.tz_convert(IST)
    out["timestamp"] = ts
    out = out.sort_values("timestamp").drop_duplicates(subset=["timestamp"], keep="last").set_index("timestamp")

    tf_u = str(target_tf).upper().strip()
    if tf_u in ("D", "1D"):
        res = out.resample("1D").agg({
            "open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"
        }).dropna(subset=["open", "high", "low", "close"])
        return res.reset_index()[cols]

    # Restrict intraday bars strictly to regular NSE session (09:15:00 - 15:29:59 IST)
    hhmm = out.index.hour * 100 + out.index.minute
    out = out[(hhmm >= 915) & (hhmm <= 1529)]
    if out.empty:
        return pd.DataFrame(columns=cols)

    tf_min = int(tf_u)
    if tf_min == 1:
        return out.reset_index()[cols]

    parts = []
    for _, day_df in out.groupby(out.index.date):
        base = day_df.index[0].replace(hour=9, minute=15, second=0, microsecond=0)
        elapsed_min = ((day_df.index - base).total_seconds() // 60).astype(int)
        bucket = (elapsed_min // tf_min) * tf_min
        bucket_ts = base + pd.to_timedelta(bucket, unit="m")
        grouped = day_df.assign(_b=bucket_ts).groupby("_b").agg({
            "open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"
        })
        grouped.index.name = "timestamp"
        parts.append(grouped)

    if not parts:
        return pd.DataFrame(columns=cols)
    return pd.concat(parts).sort_index().reset_index()[cols]


def _jstt_lookback_days(scan_tf: str, bo_mode: str = "PD", max_back_days: int = 0) -> int:
    """Compute calendar lookback days so EMA(14)/RSI(14)/EMA(21), SMMA(21), HTFSMA, BO & Back Days are valid.

    Dynamic HTFSMA bar requirements (htf_lenBase = 21):
      - 5m  -> 15m (63 bars ~ 1 day)      [Upstox 1m max ~29 cal days]
      - 15m -> 60m (84 bars ~ 3.5 days)   [Upstox 1m max ~29 cal days]
      - 30m -> 120m (84 bars ~ 7 days)    [30m history: 75-95 days]
      - 60m -> 240m (84 bars ~ 12 days)   [30m history: 75-95 days]
      - 120m -> 1D (252 bars ~ 63 days)   [30m history: 150-180 days]
      - 240m -> 1D (126 bars ~ 63 days)   [30m history: 150-180 days]
      - D   -> 1W (147 bars ~ 215 days)   [day history: 320-360 days]
    """
    tf_u = str(scan_tf).upper().strip()
    extra_back = max(0, int(max_back_days)) * 2
    if tf_u in ("D", "1D"):
        base = 340 if bo_mode == "PM" else 310
        return base + extra_back
    if tf_u in ("120", "240"):
        return 175 + extra_back
    if tf_u in ("30", "60"):
        base = 85 if bo_mode == "PM" else 65
        return base + extra_back
    # 5m / 15m intraday: Upstox allows up to ~30 calendar days of 1minute history
    return min(29, max(26, 20 + extra_back))


def _upstox_fetch_range(
    client,
    encoded_key: str,
    interval: str,
    from_date: str,
    to_date: str,
    headers: Dict[str, str],
    include_intraday: bool = False,
) -> pd.DataFrame:
    rows = []
    try:
        hist_url = f"https://api.upstox.com/v2/historical-candle/{encoded_key}/{interval}/{to_date}/{from_date}"
        for attempt in range(2):
            res_h = client.get(hist_url, headers=headers, timeout=14)
            if res_h.status_code == 429 and attempt == 0:
                time.sleep(0.6)
                continue
            break
        if res_h.status_code == 200:
            rows.extend(res_h.json().get("data", {}).get("candles", []))

        if include_intraday and interval != "day":
            intra_url = f"https://api.upstox.com/v2/historical-candle/intraday/{encoded_key}/{interval}"
            for attempt in range(2):
                res_i = client.get(intra_url, headers=headers, timeout=10)
                if res_i.status_code == 429 and attempt == 0:
                    time.sleep(0.6)
                    continue
                break
            if res_i.status_code == 200:
                rows.extend(res_i.json().get("data", {}).get("candles", []))
    except Exception:
        return pd.DataFrame()

    if not rows:
        return pd.DataFrame()

    raw_cols = ["timestamp", "open", "high", "low", "close", "volume", "oi"][: len(rows[0])]
    df = pd.DataFrame(rows, columns=raw_cols)
    if "volume" not in df.columns:
        df["volume"] = 0.0
    return df[["timestamp", "open", "high", "low", "close", "volume"]]


def _upstox_fetch_30m_chunked(
    client,
    encoded_key: str,
    start_dt: datetime,
    end_dt: datetime,
    headers: Dict[str, str],
    chunk_days: int = 80,
) -> pd.DataFrame:
    parts: List[pd.DataFrame] = []
    cur_end = end_dt
    while cur_end > start_dt:
        cur_start = max(start_dt, cur_end - timedelta(days=chunk_days))
        include_intra = cur_end.date() == end_dt.date()
        part = _upstox_fetch_range(
            client,
            encoded_key,
            "30minute",
            cur_start.strftime("%Y-%m-%d"),
            cur_end.strftime("%Y-%m-%d"),
            headers,
            include_intraday=include_intra,
        )
        if not part.empty:
            parts.append(part)
        cur_end = cur_start - timedelta(days=1)
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)


def fetch_candles_upstox(
    instrument_key: str,
    access_token: str,
    scan_tf: str = "60",
    bo_mode: str = "PD",
    max_back_days: int = 0,
    session: Optional[requests.Session] = None,
) -> pd.DataFrame:
    """Fetch historical + intraday OHLCV candles from Upstox v2 API."""
    if not instrument_key or not access_token:
        return pd.DataFrame()

    now_ist = datetime.now(IST)
    tf_u = str(scan_tf).upper().strip()
    lookback_days = _jstt_lookback_days(tf_u, bo_mode, max_back_days)
    start_dt = now_ist - timedelta(days=lookback_days)

    encoded_key = quote(instrument_key, safe="")
    to_date = now_ist.strftime("%Y-%m-%d")
    from_date = start_dt.strftime("%Y-%m-%d")

    headers = {"Accept": "application/json", "Authorization": f"Bearer {access_token}"}
    client = session or requests

    if tf_u in ("D", "1D"):
        df = _upstox_fetch_range(client, encoded_key, "day", from_date, to_date, headers, include_intraday=False)
        try:
            intra_url = f"https://api.upstox.com/v2/historical-candle/intraday/{encoded_key}/30minute"
            res_i = client.get(intra_url, headers=headers, timeout=10)
            if res_i.status_code == 200:
                i_rows = res_i.json().get("data", {}).get("candles", [])
                if i_rows:
                    raw_cols = ["timestamp", "open", "high", "low", "close", "volume", "oi"][: len(i_rows[0])]
                    df_i = pd.DataFrame(i_rows, columns=raw_cols)
                    if "volume" not in df_i.columns:
                        df_i["volume"] = 0.0
                    df_i = df_i[["timestamp", "open", "high", "low", "close", "volume"]]
                    df_i_clean = resample_ohlcv(df_i, "30")
                    if not df_i_clean.empty:
                        df_i_day = resample_ohlcv(df_i_clean, "D")
                        df = pd.concat([df, df_i_day], ignore_index=True) if not df.empty else df_i_day
        except Exception:
            pass
        return resample_ohlcv(df, "D")

    if tf_u in ("30", "60", "120", "240"):
        df = _upstox_fetch_30m_chunked(client, encoded_key, start_dt, now_ist, headers, chunk_days=80)
        return resample_ohlcv(df, tf_u)

    df = _upstox_fetch_range(client, encoded_key, "1minute", from_date, to_date, headers, include_intraday=True)
    return resample_ohlcv(df, tf_u)


def fetch_candles_definedge(
    definedge_key: str,
    access_token: str,
    scan_tf: str = "60",
    bo_mode: str = "PD",
    max_back_days: int = 0,
    session: Optional[requests.Session] = None,
) -> pd.DataFrame:
    """Fetch historical OHLCV candles from Definedge SDS history API."""
    if not definedge_key or not access_token:
        return pd.DataFrame()

    norm = _normalize_definedge_key(definedge_key)
    exch, token_str = norm.split("|", 1)
    now_ist = datetime.now(IST)
    tf_u = str(scan_tf).upper().strip()
    lookback = _jstt_lookback_days(tf_u, bo_mode, max_back_days)

    tf_param = "day" if tf_u in ("D", "1D") else "minute"
    from_str = (now_ist - timedelta(days=lookback)).strftime("%d%m%Y0915")
    to_str = now_ist.strftime("%d%m%Y1530")
    url = f"https://data.definedgesecurities.com/sds/history/{exch}/{token_str}/{tf_param}/{from_str}/{to_str}"

    client = session or requests
    try:
        res = client.get(url, headers={"Authorization": access_token}, timeout=14)
        if res.status_code != 200 or not res.text.strip():
            return pd.DataFrame()

        text = res.text.strip()
        if text.startswith("{"):
            return pd.DataFrame()

        raw_df = pd.read_csv(io.StringIO(text), header=None)
        if raw_df.shape[1] < 5:
            return pd.DataFrame()

        if raw_df.shape[1] >= 6:
            df = raw_df.iloc[:, :6].copy()
            df.columns = ["timestamp", "open", "high", "low", "close", "volume"]
        else:
            df = raw_df.iloc[:, :5].copy()
            df.columns = ["timestamp", "open", "high", "low", "close"]
            df["volume"] = 0.0

        df["timestamp"] = pd.to_datetime(df["timestamp"].astype(str), format="%d%m%Y%H%M", errors="coerce")
        df = df.dropna(subset=["timestamp"])
        if df.empty:
            return pd.DataFrame()

        return resample_ohlcv(df, tf_u)
    except Exception:
        return pd.DataFrame()


def fetch_candles_batch(
    instruments: List[Dict[str, str]],
    access_token: str,
    provider: str = "Upstox",
    scan_tf: str = "60",
    bo_mode: str = "PD",
    max_back_days: int = 0,
    max_workers: int = 8,
    progress_callback=None,
) -> Dict[str, pd.DataFrame]:
    """Fetch OHLCV candle DataFrames concurrently for resolved instruments."""
    if not instruments or not access_token:
        return {}

    session = requests.Session()
    adapter = HTTPAdapter(pool_connections=max_workers, pool_maxsize=max_workers)
    session.mount("https://", adapter)

    def _worker(inst: Dict[str, str]) -> Tuple[str, pd.DataFrame]:
        sym = inst["symbol"]
        if provider == "Upstox":
            df = fetch_candles_upstox(
                inst["upstox_key"], access_token,
                scan_tf=scan_tf, bo_mode=bo_mode, max_back_days=max_back_days, session=session,
            )
        else:
            df = fetch_candles_definedge(
                inst["definedge_key"], access_token,
                scan_tf=scan_tf, bo_mode=bo_mode, max_back_days=max_back_days, session=session,
            )
        return sym, df

    out: Dict[str, pd.DataFrame] = {}
    total = len(instruments)
    done = 0
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [executor.submit(_worker, inst) for inst in instruments]
            for fut in concurrent.futures.as_completed(futures):
                done += 1
                try:
                    sym, df = fut.result()
                    if df is not None and not df.empty:
                        out[sym] = df
                except Exception:
                    pass
                if progress_callback is not None:
                    try:
                        progress_callback(done, total)
                    except Exception:
                        pass
    finally:
        session.close()
    return out
