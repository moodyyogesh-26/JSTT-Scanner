"""Definedge, Upstox, and AliceBlue authentication, LTP, and OHLCV candle fetchers for JSTT Scanner."""

from __future__ import annotations

import concurrent.futures
import hashlib
import io
import json
import os
import pickle
import re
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
# ALICEBLUE ANT OPEN API AUTH (OAuth appCode -> authCode -> userSession)
# =====================================================================
ALICEBLUE_BASE_URL = "https://a3.aliceblueonline.com"
ALICEBLUE_LOGIN_URL_TEMPLATE = "https://ant.aliceblueonline.com/?appcode={app_code}"


def get_aliceblue_login_url(app_code: str) -> str:
    return ALICEBLUE_LOGIN_URL_TEMPLATE.format(app_code=str(app_code).strip())


def login_aliceblue_get_session(
    user_id: str, auth_code: str, api_secret: str
) -> Tuple[Optional[Dict[str, str]], str]:
    """Exchange AliceBlue (userId, authCode, apiSecret) for Bearer userSession JWT."""
    try:
        uid = str(user_id).strip()
        acode = str(auth_code).strip()
        secret = str(api_secret).strip()
        if not (uid and acode and secret):
            return None, "Please enter User ID, Auth Code, and API Secret."

        checksum = hashlib.sha256(f"{uid}{acode}{secret}".encode("utf-8")).hexdigest()
        url = f"{ALICEBLUE_BASE_URL}/open-api/od/v1/vendor/getUserDetails"
        res = requests.post(url, json={"checkSum": checksum}, timeout=12)
        if res.status_code != 200:
            return None, f"AliceBlue Login Failed ({res.status_code}): {res.text}"
        data = res.json()
        stat = str(data.get("stat", "")).lower()
        if stat not in ("ok", "success") and not data.get("userSession"):
            return None, f"AliceBlue Login Error: {data.get('emsg', data.get('message', res.text))}"

        user_session = data.get("userSession", "")
        if user_session:
            return {
                "user_session": user_session,
                "client_id": str(data.get("clientId", uid)),
            }, "Success"
        return None, f"No userSession returned. Response: {res.text}"
    except Exception as e:
        return None, f"AliceBlue Login Exception: {e}"


def _parse_aliceblue_key(k: str) -> Tuple[str, str]:
    """Split 'NSE|22', 'NFO|54957', or 'NSE::index|26000' into (exchange, token)."""
    if "|" in k:
        exch, tok = k.split("|", 1)
        return exch.strip(), tok.strip()
    return "NSE", k.strip()


def fetch_ltp_aliceblue(aliceblue_keys: List[str], user_session: str) -> Dict[str, float]:
    """Batch LTP snapshot via AliceBlue POST /ChartAPIService/chart/get/multi/ohlc."""
    if not user_session or not aliceblue_keys:
        return {}

    url = f"{ALICEBLUE_BASE_URL}/open-api/od/ChartAPIService/chart/get/multi/ohlc"
    headers = {
        "Accept": "application/json",
        "Content-Type": "application/json",
        "Authorization": f"Bearer {user_session}",
    }

    orig_lookup: Dict[Tuple[str, str], str] = {}
    payload_items: List[Dict[str, str]] = []
    for k in aliceblue_keys:
        exch, tok = _parse_aliceblue_key(k)
        if not tok:
            continue
        orig_lookup[(exch, tok)] = k
        if exch == "NSE::index":
            orig_lookup.setdefault(("NSE", tok), k)
        payload_items.append({"exchange": exch, "token": tok})

    results: Dict[str, float] = {}
    session = requests.Session()
    try:
        for i in range(0, len(payload_items), 50):
            chunk = payload_items[i : i + 50]
            try:
                res = session.post(url, headers=headers, json=chunk, timeout=10)
                if res.status_code != 200:
                    continue
                data = res.json()
                items = data.get("data", []) if isinstance(data, dict) else []
                for item in items:
                    exch = str(item.get("exchange", "NSE")).strip()
                    tok = str(item.get("tk", item.get("token", ""))).strip()
                    raw_ltp = item.get("ltp", item.get("lp", 0.0))
                    try:
                        price = float(raw_ltp or 0.0)
                    except (TypeError, ValueError):
                        price = 0.0
                    if price > 0:
                        orig_k = orig_lookup.get((exch, tok)) or orig_lookup.get(("NSE::index", tok))
                        if orig_k:
                            results[orig_k] = price
            except Exception:
                pass
    finally:
        session.close()
    return results


# =====================================================================
# LTP SNAPSHOT (Upstox REST + AliceBlue + Definedge WS/REST fallback)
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
    """Fetch LTP snapshot using Upstox REST, AliceBlue multi-OHLC, or Definedge WS/REST."""
    if not access_token or not instrument_keys:
        return {}

    unique_keys = [k for k in dict.fromkeys(instrument_keys) if k]
    results: Dict[str, float] = {}

    if provider == "AliceBlue":
        return fetch_ltp_aliceblue(unique_keys, access_token)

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
                                nk = k.replace(":", "|")
                                results[nk] = price
                                results[nk.upper()] = price
                                token = v.get("instrument_token")
                                if token:
                                    nt = token.replace(":", "|")
                                    results[nt] = price
                                    results[nt.upper()] = price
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
      - 5m  -> 15m (63 bars ~ 1 day)
      - 15m -> 60m (84 bars ~ 3.5 days)
      - 30m -> 120m (84 bars ~ 7 days)
      - 60m -> 240m (84 bars ~ 12 days)
      - 120m -> 1D (252 bars ~ 63 days)
      - 240m -> 1D (126 bars ~ 63 days)
      - D   -> 1W (147 bars ~ 215 days)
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
    if tf_u in ("2", "3"):
        # Short intraday TFs: keep range compact for fast loads & Upstox limits
        if bo_mode == "PD" and int(max_back_days) <= 3:
            return 10
        return min(18, max(12, 10 + extra_back))
    # 5m / 10m / 15m intraday: keep payload compact & fast while covering HTFSMA(84) + warmup + BO
    if bo_mode == "PD" and int(max_back_days) <= 3:
        return 20
    if bo_mode == "PW" and int(max_back_days) <= 5:
        return 24
    return min(29, max(26, 20 + extra_back))


# =====================================================================
# PERSISTENT DISK CANDLE CACHE (Fast reloads, avoids Upstox 429 storms)
# =====================================================================
CANDLE_CACHE_DIR = os.path.join("data", "candle_cache")


def _candle_cache_path(provider: str, scan_tf: str, key: str) -> str:
    safe_key = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(key))
    sub = os.path.join(CANDLE_CACHE_DIR, provider.lower(), str(scan_tf))
    return os.path.join(sub, f"{safe_key}.pkl")


def _last_expected_trading_date_str(now_ist: datetime) -> str:
    d = now_ist.date()
    hm = (now_ist.hour, now_ist.minute)
    if d.weekday() == 5:
        d = d - timedelta(days=1)
    elif d.weekday() == 6:
        d = d - timedelta(days=2)
    elif hm < (9, 15):
        d = d - timedelta(days=3 if d.weekday() == 0 else 1)
    return d.strftime("%Y-%m-%d")


def _is_market_closed_ist(now_ist: datetime) -> bool:
    if now_ist.weekday() >= 5:
        return True
    hm = (now_ist.hour, now_ist.minute)
    return hm < (9, 15) or hm >= (15, 40)


def _load_disk_candle(
    provider: str,
    scan_tf: str,
    key: str,
    min_lookback_days: int,
) -> Tuple[Optional[pd.DataFrame], bool]:
    path = _candle_cache_path(provider, scan_tf, key)
    if not os.path.exists(path):
        return None, False
    try:
        with open(path, "rb") as f:
            payload = pickle.load(f)
        if not isinstance(payload, dict):
            return None, False
        saved_lb = int(payload.get("lookback", 0))
        if saved_lb < int(min_lookback_days):
            return None, False
        saved_at = float(payload.get("saved_at", 0.0))
        df = payload.get("df")
        is_empty = bool(payload.get("empty", False))
        now_ist = datetime.now(IST)
        saved_ist = datetime.fromtimestamp(saved_at, tz=IST) if saved_at > 0 else None
        if saved_ist is None:
            return None, False

        expected_date = _last_expected_trading_date_str(now_ist)
        saved_date = saved_ist.strftime("%Y-%m-%d")
        closed_now = _is_market_closed_ist(now_ist)

        if is_empty:
            age_sec = time.time() - saved_at
            if closed_now and saved_date >= expected_date:
                return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"]), True
            if not closed_now and saved_date == now_ist.strftime("%Y-%m-%d") and age_sec < 900:
                return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"]), True
            return None, False

        if df is None or not isinstance(df, pd.DataFrame) or df.empty:
            return None, False

        if closed_now:
            if saved_date > expected_date or (
                saved_date == expected_date and _is_market_closed_ist(saved_ist) and (saved_ist.hour, saved_ist.minute) >= (15, 40)
            ) or (now_ist.weekday() >= 5 and saved_date >= expected_date and (saved_ist.date() > datetime.strptime(expected_date, "%Y-%m-%d").date() or (saved_ist.hour, saved_ist.minute) >= (15, 40))):
                return df, True
            if saved_date >= expected_date and now_ist.date() > datetime.strptime(expected_date, "%Y-%m-%d").date():
                return df, True
            return df, False

        if saved_date == now_ist.strftime("%Y-%m-%d"):
            return df, False
        if saved_date >= expected_date or saved_date == (now_ist.date() - timedelta(days=3 if now_ist.weekday() == 0 else 1)).strftime("%Y-%m-%d"):
            return df, False
        return None, False
    except Exception:
        return None, False


def _save_disk_candle(
    provider: str,
    scan_tf: str,
    key: str,
    df: pd.DataFrame,
    lookback_days: int,
) -> None:
    try:
        path = _candle_cache_path(provider, scan_tf, key)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        payload = {
            "saved_at": time.time(),
            "lookback": int(lookback_days),
            "empty": bool(df is None or df.empty),
            "df": df if (df is not None and not df.empty) else None,
        }
        tmp_path = f"{path}.{os.getpid()}.{time.monotonic_ns()}.tmp"
        with open(tmp_path, "wb") as f:
            pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp_path, path)
    except Exception:
        pass


def _get_with_retry(client, url: str, headers: Dict[str, str], timeout=(5, 10), retries: int = 2):
    for attempt in range(retries + 1):
        try:
            res = client.get(url, headers=headers, timeout=timeout)
            if res.status_code == 200:
                return res
            if res.status_code == 429 and attempt < retries:
                ra = res.headers.get("Retry-After")
                try:
                    wait_s = min(3.0, max(0.4, float(ra))) if ra else 0.8 * (attempt + 1)
                except ValueError:
                    wait_s = 0.8 * (attempt + 1)
                time.sleep(wait_s)
                continue
            if res.status_code in (500, 502, 503, 504) and attempt < retries:
                time.sleep(0.5 * (attempt + 1))
                continue
            return res
        except Exception:
            if attempt < retries:
                time.sleep(0.4 * (attempt + 1))
                continue
            return None
    return None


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
    hist_url = f"https://api.upstox.com/v2/historical-candle/{encoded_key}/{interval}/{to_date}/{from_date}"
    res_h = _get_with_retry(client, hist_url, headers=headers, timeout=14)
    if res_h is not None and res_h.status_code == 200:
        try:
            rows.extend(res_h.json().get("data", {}).get("candles", []))
        except Exception:
            pass

    if include_intraday and interval != "day":
        has_today = False
        if rows:
            try:
                latest_ts = str(rows[0][0])[:10]
                if latest_ts >= to_date:
                    now_ist = datetime.now(IST)
                    if now_ist.weekday() >= 5 or (now_ist.hour, now_ist.minute) >= (15, 40):
                        has_today = True
            except Exception:
                pass
        if not has_today:
            intra_url = f"https://api.upstox.com/v2/historical-candle/intraday/{encoded_key}/{interval}"
            res_i = _get_with_retry(client, intra_url, headers=headers, timeout=10)
            if res_i is not None and res_i.status_code == 200:
                try:
                    rows.extend(res_i.json().get("data", {}).get("candles", []))
                except Exception:
                    pass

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


UPSTOX_V3_TF_MAP: Dict[str, Tuple[str, str]] = {
    "2": ("minutes", "2"),
    "3": ("minutes", "3"),
    "5": ("minutes", "5"),
    "10": ("minutes", "10"),
    "15": ("minutes", "15"),
    "30": ("minutes", "30"),
    "60": ("hours", "1"),
    "120": ("hours", "2"),
    "240": ("hours", "4"),
    "D": ("days", "1"),
}


def _clean_upstox_rows(rows: list, scan_tf: str) -> pd.DataFrame:
    cols = ["timestamp", "open", "high", "low", "close", "volume"]
    if not rows:
        return pd.DataFrame(columns=cols)
    raw_cols = ["timestamp", "open", "high", "low", "close", "volume", "oi"][: len(rows[0])]
    df = pd.DataFrame(rows, columns=raw_cols)
    if "volume" not in df.columns:
        df["volume"] = 0.0
    df = df[cols]
    ts = pd.to_datetime(df["timestamp"])
    if ts.dt.tz is None:
        ts = ts.dt.tz_localize(IST)
    else:
        ts = ts.dt.tz_convert(IST)
    df["timestamp"] = ts
    if str(scan_tf).upper().strip() not in ("D", "1D"):
        hhmm = df["timestamp"].dt.hour * 100 + df["timestamp"].dt.minute
        df = df[(hhmm >= 915) & (hhmm <= 1529)]
    if df.empty:
        return pd.DataFrame(columns=cols)
    return (
        df.sort_values("timestamp")
        .drop_duplicates(subset=["timestamp"], keep="last")
        .reset_index(drop=True)
    )


def _upstox_fetch_v3(
    client,
    encoded_key: str,
    scan_tf: str,
    from_date: str,
    to_date: str,
    headers: Dict[str, str],
) -> Tuple[Optional[pd.DataFrame], str]:
    mapping = UPSTOX_V3_TF_MAP.get(str(scan_tf).upper().strip())
    if not mapping:
        return None, "unsupported"
    unit, interval = mapping
    rows = []
    hist_url = f"https://api.upstox.com/v3/historical-candle/{encoded_key}/{unit}/{interval}/{to_date}/{from_date}"
    res_h = _get_with_retry(client, hist_url, headers=headers, timeout=(5, 10), retries=2)
    if res_h is None:
        return None, "transient"
    if res_h.status_code in (400, 404):
        return None, "unsupported"
    if res_h.status_code != 200:
        return None, "transient"
    try:
        rows.extend(res_h.json().get("data", {}).get("candles", []))
    except Exception:
        return None, "transient"

    need_intra = True
    now_ist = datetime.now(IST)
    if now_ist.weekday() >= 5 or (now_ist.hour, now_ist.minute) < (9, 15):
        need_intra = False
    elif rows:
        latest_date = str(rows[0][0])[:10]
        if latest_date >= to_date and (now_ist.hour, now_ist.minute) >= (15, 40):
            need_intra = False

    if need_intra:
        intra_url = f"https://api.upstox.com/v3/historical-candle/intraday/{encoded_key}/{unit}/{interval}"
        res_i = _get_with_retry(client, intra_url, headers=headers, timeout=(4, 8), retries=1)
        if res_i is not None and res_i.status_code == 200:
            try:
                rows.extend(res_i.json().get("data", {}).get("candles", []))
            except Exception:
                pass

    return _clean_upstox_rows(rows, scan_tf), "ok"


def _upstox_fetch_intraday_only(
    client,
    encoded_key: str,
    scan_tf: str,
    headers: Dict[str, str],
) -> Optional[pd.DataFrame]:
    tf_u = str(scan_tf).upper().strip()
    mapping = UPSTOX_V3_TF_MAP.get(tf_u)
    if mapping:
        unit, interval = mapping
        url = f"https://api.upstox.com/v3/historical-candle/intraday/{encoded_key}/{unit}/{interval}"
        res = _get_with_retry(client, url, headers=headers, timeout=(4, 8), retries=1)
        if res is not None and res.status_code == 200:
            try:
                rows = res.json().get("data", {}).get("candles", [])
                return _clean_upstox_rows(rows, tf_u)
            except Exception:
                return None
        if res is None or res.status_code not in (400, 404):
            return None
    v2_int = "30minute" if tf_u in ("30", "60", "120", "240") else "1minute"
    url = f"https://api.upstox.com/v2/historical-candle/intraday/{encoded_key}/{v2_int}"
    res = _get_with_retry(client, url, headers=headers, timeout=(4, 8), retries=1)
    if res is None or res.status_code != 200:
        return None
    try:
        rows = res.json().get("data", {}).get("candles", [])
        if not rows:
            return pd.DataFrame()
        raw_cols = ["timestamp", "open", "high", "low", "close", "volume", "oi"][: len(rows[0])]
        df_i = pd.DataFrame(rows, columns=raw_cols)
        if "volume" not in df_i.columns:
            df_i["volume"] = 0.0
        return resample_ohlcv(df_i[["timestamp", "open", "high", "low", "close", "volume"]], tf_u)
    except Exception:
        return None


def fetch_candles_upstox(
    instrument_key: str,
    access_token: str,
    scan_tf: str = "15",
    bo_mode: str = "PD",
    max_back_days: int = 0,
    session: Optional[requests.Session] = None,
    use_disk_cache: bool = True,
) -> pd.DataFrame:
    """Fetch native OHLCV candles from Upstox v3 with persistent disk cache & safe v2 fallback."""
    if not instrument_key or not access_token:
        return pd.DataFrame()

    now_ist = datetime.now(IST)
    tf_u = str(scan_tf).upper().strip()
    lookback_days = _jstt_lookback_days(tf_u, bo_mode, max_back_days)
    encoded_key = quote(instrument_key, safe="")
    headers = {"Accept": "application/json", "Authorization": f"Bearer {access_token}"}
    client = session or requests

    cached_df: Optional[pd.DataFrame] = None
    if use_disk_cache:
        cached_df, is_fresh = _load_disk_candle("Upstox", tf_u, instrument_key, lookback_days)
        if cached_df is not None and is_fresh:
            return cached_df
        if cached_df is not None and not cached_df.empty and tf_u not in ("D", "1D") and not _is_market_closed_ist(now_ist):
            df_intra = _upstox_fetch_intraday_only(client, encoded_key, tf_u, headers)
            if df_intra is not None and not df_intra.empty:
                merged = (
                    pd.concat([cached_df, df_intra], ignore_index=True)
                    .sort_values("timestamp")
                    .drop_duplicates(subset=["timestamp"], keep="last")
                    .reset_index(drop=True)
                )
                _save_disk_candle("Upstox", tf_u, instrument_key, merged, lookback_days)
                return merged
            return cached_df

    start_dt = now_ist - timedelta(days=lookback_days)
    to_date = now_ist.strftime("%Y-%m-%d")
    from_date = start_dt.strftime("%Y-%m-%d")

    df_v3, status = _upstox_fetch_v3(client, encoded_key, tf_u, from_date, to_date, headers)
    if status == "ok" and df_v3 is not None:
        if use_disk_cache:
            _save_disk_candle("Upstox", tf_u, instrument_key, df_v3, lookback_days)
        return df_v3
    if status == "transient":
        return cached_df if (use_disk_cache and cached_df is not None) else pd.DataFrame()

    # Fallback path: Upstox v2
    if tf_u in ("D", "1D"):
        df = _upstox_fetch_range(client, encoded_key, "day", from_date, to_date, headers, include_intraday=False)
        if not _is_market_closed_ist(now_ist):
            try:
                intra_url = f"https://api.upstox.com/v2/historical-candle/intraday/{encoded_key}/30minute"
                res_i = _get_with_retry(client, intra_url, headers=headers, timeout=(4, 8), retries=1)
                if res_i is not None and res_i.status_code == 200:
                    i_rows = res_i.json().get("data", {}).get("candles", [])
                    if i_rows:
                        raw_cols = ["timestamp", "open", "high", "low", "close", "volume", "oi"][: len(i_rows[0])]
                        df_i = pd.DataFrame(i_rows, columns=raw_cols)
                        if "volume" not in df_i.columns:
                            df_i["volume"] = 0.0
                        df_i_clean = resample_ohlcv(df_i[["timestamp", "open", "high", "low", "close", "volume"]], "30")
                        if not df_i_clean.empty:
                            df_i_day = resample_ohlcv(df_i_clean, "D")
                            df = pd.concat([df, df_i_day], ignore_index=True) if not df.empty else df_i_day
            except Exception:
                pass
        res_df = resample_ohlcv(df, "D")
    elif tf_u in ("30", "60", "120", "240"):
        df = _upstox_fetch_30m_chunked(client, encoded_key, start_dt, now_ist, headers, chunk_days=80)
        res_df = resample_ohlcv(df, tf_u)
    else:
        df = _upstox_fetch_range(client, encoded_key, "1minute", from_date, to_date, headers, include_intraday=True)
        res_df = resample_ohlcv(df, tf_u)

    if use_disk_cache and not res_df.empty:
        _save_disk_candle("Upstox", tf_u, instrument_key, res_df, lookback_days)
    return res_df


def fetch_candles_definedge(
    definedge_key: str,
    access_token: str,
    scan_tf: str = "15",
    bo_mode: str = "PD",
    max_back_days: int = 0,
    session: Optional[requests.Session] = None,
    use_disk_cache: bool = True,
) -> pd.DataFrame:
    """Fetch historical OHLCV candles from Definedge SDS history API with disk cache."""
    if not definedge_key or not access_token:
        return pd.DataFrame()

    norm = _normalize_definedge_key(definedge_key)
    exch, token_str = norm.split("|", 1)
    now_ist = datetime.now(IST)
    tf_u = str(scan_tf).upper().strip()
    lookback = _jstt_lookback_days(tf_u, bo_mode, max_back_days)

    cached_df: Optional[pd.DataFrame] = None
    today_only_refresh = False
    if use_disk_cache:
        cached_df, is_fresh = _load_disk_candle("Definedge", tf_u, definedge_key, lookback)
        if cached_df is not None and is_fresh:
            return cached_df
        if cached_df is not None and not cached_df.empty and tf_u not in ("D", "1D") and not _is_market_closed_ist(now_ist):
            today_only_refresh = True

    tf_param = "day" if tf_u in ("D", "1D") else "minute"
    from_str = now_ist.strftime("%d%m%Y0915") if today_only_refresh else (now_ist - timedelta(days=lookback)).strftime("%d%m%Y0915")
    to_str = now_ist.strftime("%d%m%Y1530")
    url = f"https://data.definedgesecurities.com/sds/history/{exch}/{token_str}/{tf_param}/{from_str}/{to_str}"

    client = session or requests
    try:
        res = _get_with_retry(client, url, headers={"Authorization": access_token}, timeout=(5, 10), retries=1)
        if res is None or res.status_code != 200:
            return cached_df if cached_df is not None else pd.DataFrame()

        text = res.text.strip()
        if not text:
            if not today_only_refresh and use_disk_cache:
                _save_disk_candle("Definedge", tf_u, definedge_key, pd.DataFrame(), lookback)
            return cached_df if cached_df is not None else pd.DataFrame()
        if text.startswith("{"):
            return cached_df if cached_df is not None else pd.DataFrame()

        raw_df = pd.read_csv(io.StringIO(text), header=None)
        if raw_df.shape[1] < 5:
            return cached_df if cached_df is not None else pd.DataFrame()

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
            return cached_df if cached_df is not None else pd.DataFrame()

        res_df = resample_ohlcv(df, tf_u)
        if today_only_refresh and cached_df is not None and not cached_df.empty and not res_df.empty:
            res_df = (
                pd.concat([cached_df, res_df], ignore_index=True)
                .sort_values("timestamp")
                .drop_duplicates(subset=["timestamp"], keep="last")
                .reset_index(drop=True)
            )
        if use_disk_cache and not res_df.empty:
            _save_disk_candle("Definedge", tf_u, definedge_key, res_df, lookback)
        return res_df
    except Exception:
        return cached_df if cached_df is not None else pd.DataFrame()


def fetch_candles_aliceblue(
    aliceblue_key: str,
    user_session: str,
    scan_tf: str = "15",
    bo_mode: str = "PD",
    max_back_days: int = 0,
    session: Optional[requests.Session] = None,
    today_only: bool = False,
    use_disk_cache: bool = True,
) -> pd.DataFrame:
    """Fetch OHLCV candles from AliceBlue POST /ChartAPIService/api/chart/history with disk cache."""
    if not aliceblue_key or not user_session:
        return pd.DataFrame()

    exch, tok = _parse_aliceblue_key(aliceblue_key)
    now_ist = datetime.now(IST)
    tf_u = str(scan_tf).upper().strip()
    lookback = _jstt_lookback_days(tf_u, bo_mode, max_back_days)

    cached_df: Optional[pd.DataFrame] = None
    eff_today_only = bool(today_only)
    if use_disk_cache and not today_only:
        cached_df, is_fresh = _load_disk_candle("AliceBlue", tf_u, aliceblue_key, lookback)
        if cached_df is not None and is_fresh:
            return cached_df
        if cached_df is not None and not cached_df.empty and tf_u not in ("D", "1D") and not _is_market_closed_ist(now_ist):
            eff_today_only = True

    start_dt = now_ist.replace(hour=9, minute=15, second=0, microsecond=0) if eff_today_only else (now_ist - timedelta(days=lookback))
    resolution = "D" if tf_u in ("D", "1D") else "1"
    payload = {
        "token": str(tok),
        "resolution": resolution,
        "from": str(int(start_dt.timestamp() * 1000)),
        "to": str(int(now_ist.timestamp() * 1000)),
        "exchange": exch,
    }
    url = f"{ALICEBLUE_BASE_URL}/open-api/od/ChartAPIService/api/chart/history"
    headers = {
        "Accept": "application/json",
        "Content-Type": "application/json",
        "Authorization": f"Bearer {user_session}",
    }

    client = session or requests
    for attempt in range(3):
        try:
            res = client.post(url, headers=headers, json=payload, timeout=(5, 10))
            if res.status_code == 200:
                data = res.json()
                rows = data.get("result", []) if isinstance(data, dict) else []
                if not rows:
                    if use_disk_cache and not today_only and not eff_today_only:
                        _save_disk_candle("AliceBlue", tf_u, aliceblue_key, pd.DataFrame(), lookback)
                    return cached_df if cached_df is not None else pd.DataFrame()
                df = pd.DataFrame(rows).rename(columns={"time": "timestamp"})
                if "volume" not in df.columns:
                    df["volume"] = 0.0
                required = ["timestamp", "open", "high", "low", "close", "volume"]
                if not all(c in df.columns for c in required):
                    return cached_df if cached_df is not None else pd.DataFrame()
                res_df = resample_ohlcv(df[required], tf_u)
                if eff_today_only and cached_df is not None and not cached_df.empty and not res_df.empty:
                    res_df = (
                        pd.concat([cached_df, res_df], ignore_index=True)
                        .sort_values("timestamp")
                        .drop_duplicates(subset=["timestamp"], keep="last")
                        .reset_index(drop=True)
                    )
                if use_disk_cache and not today_only and not res_df.empty:
                    _save_disk_candle("AliceBlue", tf_u, aliceblue_key, res_df, lookback)
                return res_df
            if res.status_code in (429, 500, 502, 503, 504) and attempt < 2:
                time.sleep(0.5 * (attempt + 1))
                continue
            return cached_df if cached_df is not None else pd.DataFrame()
        except Exception:
            if attempt < 2:
                time.sleep(0.4 * (attempt + 1))
                continue
            return cached_df if cached_df is not None else pd.DataFrame()
    return cached_df if cached_df is not None else pd.DataFrame()


def fetch_candles_batch(
    instruments: List[Dict[str, str]],
    access_token: str,
    provider: str = "Upstox",
    scan_tf: str = "15",
    bo_mode: str = "PD",
    max_back_days: int = 0,
    max_workers: Optional[int] = None,
    use_disk_cache: bool = True,
    progress_callback=None,
) -> Dict[str, pd.DataFrame]:
    """Fetch OHLCV candle DataFrames with disk cache, provider-tuned concurrency, and progress."""
    if not instruments or not access_token:
        return {}

    if max_workers is None:
        max_workers = 5 if provider == "Upstox" else 10

    tf_u = str(scan_tf).upper().strip()
    lookback_days = _jstt_lookback_days(tf_u, bo_mode, max_back_days)
    out: Dict[str, pd.DataFrame] = {}
    need_fetch: List[Dict[str, str]] = []

    key_col = "upstox_key" if provider == "Upstox" else ("aliceblue_key" if provider == "AliceBlue" else "definedge_key")
    total = len(instruments)
    done = 0

    if use_disk_cache:
        for inst in instruments:
            inst_k = inst.get(key_col, "")
            if inst_k:
                cached_df, is_fresh = _load_disk_candle(provider, tf_u, inst_k, lookback_days)
                if cached_df is not None and is_fresh:
                    if not cached_df.empty:
                        out[inst["symbol"]] = cached_df
                    done += 1
                    if progress_callback is not None:
                        try:
                            progress_callback(done, total)
                        except Exception:
                            pass
                    continue
            need_fetch.append(inst)
    else:
        need_fetch = list(instruments)

    if not need_fetch:
        return out

    session = requests.Session()
    adapter = HTTPAdapter(pool_connections=max_workers, pool_maxsize=max_workers)
    session.mount("https://", adapter)

    def _worker(inst: Dict[str, str]) -> Tuple[str, pd.DataFrame]:
        sym = inst["symbol"]
        if provider == "Upstox":
            df = fetch_candles_upstox(
                inst["upstox_key"], access_token,
                scan_tf=tf_u, bo_mode=bo_mode, max_back_days=max_back_days,
                session=session, use_disk_cache=use_disk_cache,
            )
        elif provider == "AliceBlue":
            df = fetch_candles_aliceblue(
                inst["aliceblue_key"], access_token,
                scan_tf=tf_u, bo_mode=bo_mode, max_back_days=max_back_days,
                session=session, use_disk_cache=use_disk_cache,
            )
        else:
            df = fetch_candles_definedge(
                inst["definedge_key"], access_token,
                scan_tf=tf_u, bo_mode=bo_mode, max_back_days=max_back_days,
                session=session, use_disk_cache=use_disk_cache,
            )
        return sym, df

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [executor.submit(_worker, inst) for inst in need_fetch]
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


def fetch_intraday_update_batch(
    instruments: List[Dict[str, str]],
    existing_map: Dict[str, pd.DataFrame],
    access_token: str,
    provider: str = "Upstox",
    scan_tf: str = "15",
    max_workers: Optional[int] = None,
) -> Dict[str, pd.DataFrame]:
    """Fast incremental refresh: fetch ONLY today's forming intraday candles (Upstox v3 / AliceBlue)."""
    now_ist = datetime.now(IST)
    tf_u = str(scan_tf).upper().strip()
    if (
        not instruments
        or not access_token
        or provider not in ("Upstox", "AliceBlue")
        or tf_u in ("D", "1D")
        or _is_market_closed_ist(now_ist)
    ):
        return existing_map

    if max_workers is None:
        max_workers = 5 if provider == "Upstox" else 10

    headers = {"Accept": "application/json", "Authorization": f"Bearer {access_token}"}
    session = requests.Session()
    adapter = HTTPAdapter(pool_connections=max_workers, pool_maxsize=max_workers)
    session.mount("https://", adapter)

    def _worker(inst: Dict[str, str]) -> Tuple[str, Optional[pd.DataFrame]]:
        sym = inst["symbol"]
        if provider == "AliceBlue":
            df_i = fetch_candles_aliceblue(
                inst["aliceblue_key"], access_token,
                scan_tf=tf_u, session=session, today_only=True,
            )
            return sym, (df_i if not df_i.empty else None)
        encoded_key = quote(inst["upstox_key"], safe="")
        df_i = _upstox_fetch_intraday_only(session, encoded_key, tf_u, headers)
        return sym, df_i

    updated = dict(existing_map)
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            for sym, df_new in executor.map(_worker, instruments):
                if df_new is None or df_new.empty:
                    continue
                prev_df = updated.get(sym)
                if prev_df is None or prev_df.empty:
                    updated[sym] = df_new
                else:
                    merged = pd.concat([prev_df, df_new], ignore_index=True)
                    updated[sym] = (
                        merged.sort_values("timestamp")
                        .drop_duplicates(subset=["timestamp"], keep="last")
                        .reset_index(drop=True)
                    )
    finally:
        session.close()
    return updated
