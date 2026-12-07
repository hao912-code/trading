"""資料層：期交所每日行情（各契約月份、日盤/夜盤）、Yahoo NQ、自備 CSV 匯入；連續月與 session K 線。

期交所日期歸屬：「盤後」列的交易日期 D = 前一交易日 15:00 開盤、D 日 05:00 收盤的夜盤，
也就是 D 日日盤之前的那一段（verify_session_alignment() 會檢查這一點）。
"""
from __future__ import annotations

import io
import logging
import os
import time
from datetime import date

import numpy as np
import pandas as pd
import requests

log = logging.getLogger(__name__)
CACHE = os.path.join("data_cache", "futures")
TAIFEX_URL = "https://www.taifex.com.tw/cht/3/futDataDown"
YAHOO_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{sym}"
UA = {"User-Agent": "Mozilla/5.0 (research script)"}


# =====================================================================
# 期交所
# =====================================================================
def _taifex_month(cid: str, y: int, m: int, session: requests.Session) -> pd.DataFrame:
    os.makedirs(os.path.join(CACHE, "taifex"), exist_ok=True)
    path = os.path.join(CACHE, "taifex", f"{cid}_{y}{m:02d}.csv")
    this_month = (y, m) >= (date.today().year, date.today().month)
    if os.path.exists(path) and not this_month:
        return _parse_taifex(open(path, encoding="utf-8").read())
    start = date(y, m, 1)
    end = (pd.Timestamp(start) + pd.offsets.MonthEnd(0)).date()
    for i in range(4):
        try:
            r = session.post(TAIFEX_URL, data={"down_type": "1", "commodity_id": cid, "commodity_id2": "",
                                               "queryStartDate": start.strftime("%Y/%m/%d"),
                                               "queryEndDate": end.strftime("%Y/%m/%d")}, timeout=60)
            r.raise_for_status()
            break
        except requests.RequestException as e:
            log.warning("TAIFEX %s %d-%02d failed (%s), retry", cid, y, m, e)
            time.sleep(3 * (i + 1))
    else:
        raise RuntimeError(f"TAIFEX download failed {cid} {y}-{m}")
    raw = r.content
    text = "" if raw.lstrip().startswith(b"<") else raw.decode("big5", errors="replace")   # 錯誤頁 = 該月無資料
    with open(path, "w", encoding="utf-8") as fh:                                           # 快取原始內容
        fh.write(text)
    time.sleep(0.6)                            # 對官方網站客氣一點
    return _parse_taifex(text)


def _parse_taifex(text: str) -> pd.DataFrame:
    if not text.strip():
        return pd.DataFrame()
    # 每列結尾多一個逗號 → index_col=False，否則第一欄（交易日期）會被當成索引
    df = pd.read_csv(io.StringIO(text), dtype=str, index_col=False)
    df.columns = [c.strip() for c in df.columns]
    return df


def taifex_daily(cid: str = "TX", start: str = "2008-01-01", end: str | None = None) -> pd.DataFrame:
    """各契約月份的日盤/夜盤日線（只保留月契約，排除週選型的週契約與價差單）。"""
    s = requests.Session()
    s.headers.update(UA)
    months = pd.period_range(pd.Timestamp(start), pd.Timestamp(end or date.today()), freq="M")
    frames = []
    for p in months:
        df = _taifex_month(cid, p.year, p.month, s)
        if len(df):
            frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df = df.rename(columns={"交易日期": "date", "契約": "cid", "到期月份(週別)": "expiry", "開盤價": "open",
                            "最高價": "high", "最低價": "low", "收盤價": "close", "成交量": "volume",
                            "結算價": "settle", "未沖銷契約數": "oi", "交易時段": "session"})
    df["expiry"] = df["expiry"].str.strip()
    df = df[df["expiry"].str.fullmatch(r"\d{6}")]                    # 只要月契約（排除 W 週契約、價差 /）
    for c in ["open", "high", "low", "close", "volume", "settle", "oi"]:
        df[c] = pd.to_numeric(df[c].str.strip().replace({"-": None}), errors="coerce")
    df["date"] = pd.to_datetime(df["date"].str.strip())
    df["session"] = df["session"].str.strip().map({"一般": "day", "盤後": "night"})
    df = df.dropna(subset=["open", "close"]).drop_duplicates(["date", "expiry", "session"])
    return df[["date", "session", "expiry", "open", "high", "low", "close", "volume", "settle", "oi"]]


def front_month(raw: pd.DataFrame) -> pd.DataFrame:
    """每個交易日以「日盤成交量最大」的月份為主力合約；夜盤沿用同一合約（主力切換只在日盤發生）。

    回傳 session 長表：date, session, expiry, OHLCV，另加 roll 標記與換月價差（新 − 舊，用於後復權）。
    """
    day = raw[raw["session"] == "day"]
    main = day.sort_values("volume").groupby("date").tail(1).set_index("date")["expiry"].sort_index()
    # 主力只能往後換（避免成交量來回跳動造成反覆換月）
    exp = main.copy()
    for i in range(1, len(exp)):
        if exp.iloc[i] < exp.iloc[i - 1]:
            exp.iloc[i] = exp.iloc[i - 1]
    # 某日選定的主力合約在該日必須有日盤資料；夜盤用「同一個 date 列」的夜盤（即當日日盤前的那段）
    # 換月規則：t 日決定的主力（以 t 日成交量），從 t+1 日的夜盤開始使用 → 避免用到當天收盤後才知道的資訊
    use = exp.shift(1).fillna(exp.iloc[0])
    rows = []
    idx = raw.set_index(["date", "session", "expiry"]).sort_index()
    prev = None
    for d, e in use.items():
        for sess in ("night", "day"):
            k = (d, sess, e)
            if k in idx.index:
                r = idx.loc[k]
                r = r.iloc[0] if isinstance(r, pd.DataFrame) else r
                rows.append({"date": d, "session": sess, "expiry": e, **{c: r[c] for c in
                             ["open", "high", "low", "close", "volume", "oi"]}, "roll": prev is not None and e != prev})
                prev = e
    out = pd.DataFrame(rows)
    out = _add_price_limits(out, raw)
    # 換月價差：換月那天前一個 session，新舊合約收盤價差（兩個合約同一時段都有價格）
    gaps = []
    for i in np.where(out["roll"])[0]:
        pr = out.iloc[i - 1]
        new_e = out.iloc[i]["expiry"]
        k_new = (pr["date"], pr["session"], new_e)
        if k_new in idx.index:
            rn = idx.loc[k_new]
            rn = rn.iloc[0] if isinstance(rn, pd.DataFrame) else rn
            gaps.append(rn["close"] - pr["close"])
        else:
            gaps.append(0.0)
    out["roll_gap"] = 0.0
    out.loc[out["roll"], "roll_gap"] = gaps
    return out


def limit_pct(d) -> float:
    """臺指期漲跌幅限制：2015-06-01 起 ±10%，之前 ±7%。"""
    return 0.10 if pd.Timestamp(d) >= pd.Timestamp("2015-06-01") else 0.07


def _add_price_limits(out: pd.DataFrame, raw: pd.DataFrame) -> pd.DataFrame:
    """每個 session 的漲跌停價（原始價格）：基準價 = 同一合約「前一交易日日盤結算價」。
    夜盤（date = D，D 日日盤之前）與 D 日日盤用同一個基準價，與期交所規則一致；換月時用新合約自己的前日結算價。
    結算價缺漏時退回前一日日盤收盤價。限制價都在 D−1 收盤後就已知，不構成前視。"""
    day = raw[raw["session"] == "day"].copy()
    day["ref"] = day["settle"].where(day["settle"] > 0, day["close"])
    ref = day.set_index(["date", "expiry"])["ref"]
    dates = pd.DatetimeIndex(sorted(day["date"].unique()))
    prev = pd.Series(dates[:-1], index=dates[1:])
    pdate = out["date"].map(prev)
    keys = list(zip(pdate, out["expiry"]))
    r = pd.Series([ref.get(k, np.nan) if pd.notna(k[0]) else np.nan for k in keys], index=out.index)
    pct = out["date"].map(limit_pct)
    out["limit_ref"] = r
    out["limit_up"] = np.floor(r * (1 + pct) + 1e-9)                   # 臺指期跳動點 1 點：漲停價無條件捨去、跌停價無條件進位
    out["limit_dn"] = np.ceil(r * (1 - pct) - 1e-9)
    return out


def back_adjust(sb: pd.DataFrame) -> pd.DataFrame:
    """後復權（比例法）：換月時把歷史價格乘上「新合約 / 舊合約」的比例，讓換月處沒有假跳空，且百分比報酬
    與原始合約一致。（差價法會把 18 年、約 −6,700 點的逆價差累積下來，2008 年價格被壓到接近 0，百分比全失真。）
    adj_factor = 原始價 / 調整價：回測引擎用它把調整後的點數換回實際點數（同一合約期間內完全精確）。"""
    sb = sb.copy()
    prev_close = sb["close"].shift(1)
    ratio = pd.Series(1.0, index=sb.index)
    ratio[sb["roll"]] = ((prev_close + sb["roll_gap"]) / prev_close)[sb["roll"]]      # 新合約價 / 舊合約價
    mult = ratio[::-1].cumprod()[::-1].shift(-1).fillna(1.0)                          # 該列之後所有換月比例的乘積
    for c in ["open", "high", "low", "close"]:
        sb["raw_" + c] = sb[c]
        sb[c] = sb[c] * mult
    sb["adj_factor"] = 1.0 / mult
    return sb


def session_bars(cid: str = "TX", start: str = "2008-01-01", end: str | None = None) -> pd.DataFrame:
    """連續月 session K 線（夜盤、日盤交錯），index 為 (date, session) 的時間順序。"""
    path = os.path.join(CACHE, f"{cid}_sessions.pkl")
    if os.path.exists(path) and time.time() - os.path.getmtime(path) < 6 * 3600:
        sb = pd.read_pickle(path)
        if "limit_up" in sb.columns:                                    # 舊快取沒有漲跌停欄位 → 重建
            return sb
    sb = back_adjust(front_month(taifex_daily(cid, start, end)))
    sb["ts"] = sb["date"] + pd.to_timedelta(np.where(sb["session"] == "night", -9 * 60, 8 * 60 + 45), unit="min")
    sb = sb.sort_values("ts").reset_index(drop=True)
    sb.to_pickle(path)
    return sb


def daily_bars(cid: str = "TX", start: str = "2008-01-01", end: str | None = None) -> pd.DataFrame:
    """日 K：夜盤（若有）＋日盤合併為一根；開盤 = 當日第一個 session 的開盤，收盤 = 日盤收盤。"""
    sb = session_bars(cid, start, end)
    g = sb.groupby("date")
    d = pd.DataFrame({"open": g["open"].first(), "high": g["high"].max(), "low": g["low"].min(),
                      "close": g["close"].last(), "volume": g["volume"].sum(), "raw_close": g["raw_close"].last(),
                      "roll": g["roll"].any(), "expiry": g["expiry"].last(), "adj_factor": g["adj_factor"].last(),
                      "raw_open": g["raw_open"].first(), "limit_up": g["limit_up"].first(), "limit_dn": g["limit_dn"].first()})
    return d


def verify_session_alignment(sb: pd.DataFrame) -> dict:
    """檢查「夜盤收盤 ≈ 同日日盤開盤」與「前日日盤收盤 ≈ 隔日夜盤開盤」（用原始價，同一合約）。"""
    n = sb[sb["session"] == "night"].set_index("date")
    d = sb[sb["session"] == "day"].set_index("date")
    common = n.index.intersection(d.index)
    same = n.loc[common, "expiry"] == d.loc[common, "expiry"]
    c = common[same.values]
    gap1 = (d.loc[c, "raw_open"] / n.loc[c, "raw_close"] - 1).abs()
    dprev = d["raw_close"].shift(1)
    c2 = c[c.isin(dprev.dropna().index)]
    gap2 = (n.loc[c2, "raw_open"] / dprev.loc[c2] - 1).abs()
    return {"nights": len(c), "median |day_open/night_close-1|": float(gap1.median()),
            "median |night_open/prev_day_close-1|": float(gap2.median())}


# =====================================================================
# Yahoo（NQ）
# =====================================================================
def yahoo_bars(sym: str = "NQ=F", interval: str = "1d", rng: str | None = None, use_cache: bool = True) -> pd.DataFrame:
    """Yahoo 連續合約（未後復權，季度換月處有小跳空）。日線取全部歷史，60 分 K 最多約 2 年。"""
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, f"yahoo_{sym.replace('=', '_')}_{interval}.pkl")
    if use_cache and os.path.exists(path) and time.time() - os.path.getmtime(path) < 6 * 3600:
        return pd.read_pickle(path)
    params = {"interval": interval, "includePrePost": "false"}
    if rng:
        params["range"] = rng
    else:
        params.update(period1=0, period2=int(time.time()))
    r = requests.get(YAHOO_URL.format(sym=sym), params=params, headers=UA, timeout=60)
    r.raise_for_status()
    res = r.json()["chart"]["result"][0]
    q = res["indicators"]["quote"][0]
    df = pd.DataFrame({k: q[k] for k in ["open", "high", "low", "close", "volume"]},
                      index=pd.to_datetime(res["timestamp"], unit="s", utc=True))
    df = df.dropna(subset=["open", "close"])
    now = pd.Timestamp.now(tz="UTC")
    if interval == "1d":
        tz = res.get("meta", {}).get("exchangeTimezoneName", "America/New_York")
        df.index = label_daily(df.index, tz)
        df = df[~df.index.duplicated(keep="last")]
        df = df[df.index <= last_complete_day(tz, now)]
    else:
        step = pd.Timedelta(interval.replace("m", "min").replace("h", "h"))
        df = df[df.index + step <= now]                                   # 丟掉還沒走完的那根
    df["raw_close"] = df["close"]
    df.to_pickle(path)
    return df


# 各交易所日線「收完」的當地時間（之後當日 K 線才算完整）；沒列出的（例如 24 小時外匯）當日一律不算完整
CLOSE_HOUR = {"America/New_York": 17, "America/Chicago": 16, "Asia/Taipei": 14}


def label_daily(ts_utc: pd.DatetimeIndex, tz: str) -> pd.DatetimeIndex:
    """日線日期一律用「交易所當地日期」。
    不可統一換成美東：台股 D 日 09:00 開盤 = UTC 01:00 = 美東 D−1 日 → 會被標早一天，
    造成「以為用前一天收盤、其實用到當天收盤」的前視偏差（tests/test_futures_data.py 會檢查）。"""
    return ts_utc.tz_convert(tz).tz_localize(None).normalize()


def last_complete_day(tz: str, now: pd.Timestamp) -> pd.Timestamp:
    local = now.tz_convert(tz)
    h = CLOSE_HOUR.get(tz)
    done_today = h is not None and local.hour >= h
    return (local.normalize() if done_today else local.normalize() - pd.Timedelta(days=1)).tz_localize(None)


# =====================================================================
# 自備資料
# =====================================================================
def load_csv(path: str, tz: str | None = None) -> pd.DataFrame:
    """匯入自備 K 線 CSV（例如 XQ、MultiCharts、券商匯出的分 K）：需有 datetime/date、open、high、low、close，volume 可選。"""
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    tcol = next(c for c in ("datetime", "date", "time", "timestamp") if c in df.columns)
    if "date" in df.columns and "time" in df.columns and tcol == "date":
        df["datetime"] = pd.to_datetime(df["date"].astype(str) + " " + df["time"].astype(str))
        tcol = "datetime"
    df.index = pd.to_datetime(df[tcol])
    if tz:
        df.index = df.index.tz_localize(tz)
    need = ["open", "high", "low", "close"]
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise ValueError(f"缺少欄位：{missing}")
    df = df[need + (["volume"] if "volume" in df.columns else [])].sort_index()
    df["raw_close"] = df["close"]
    return df
