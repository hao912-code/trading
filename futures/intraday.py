"""分 K 資料：期交所逐筆成交 → 1 分 K（大台/小台/微台，主力月合約），以及 Yahoo NQ 60 分 / 5 分 K 的累積保存。

期交所只保留最近 30 個交易日的逐筆，所以必須每天抓、累積起來（排程：.github/workflows/market-data.yml）。
累積的 1 分 K 存在 marketdata/（進 git，每天約數十 KB），不會因為容器重建而消失。

檔案 Daily_YYYY_MM_DD.zip = 交易日 D：包含 D−1 15:00 起的夜盤與 D 日日盤（與期交所日行情的歸屬一致）。
"""
from __future__ import annotations

import glob
import io
import logging
import os
import re
import time
import zipfile

import numpy as np
import pandas as pd
import requests

log = logging.getLogger(__name__)
LIST_URL = "https://www.taifex.com.tw/cht/3/dlFutPrevious30DaysSalesData"
FILE_URL = "https://www.taifex.com.tw/file/taifex/Dailydownload/DailydownloadCSV/{name}"
ROOT = "marketdata"
PRODUCTS = ("TX", "MTX", "TMF")
UA = {"User-Agent": "Mozilla/5.0 (research script)"}


def available_days(session: requests.Session) -> list[str]:
    html = session.get(LIST_URL, timeout=60).text
    return sorted(set(re.findall(r"Daily_\d{4}_\d{2}_\d{2}\.zip", html)))


def ticks_to_1m(text: str, trade_date: str) -> dict[str, pd.DataFrame]:
    """一個交易日的逐筆 → 各商品主力月合約的 1 分 K。時間為台北時間；session：day（08:45–13:45）/ night。"""
    df = pd.read_csv(io.StringIO(text), dtype=str, index_col=False)
    df.columns = [c.strip() for c in df.columns]
    df = df.rename(columns={"成交日期": "d", "商品代號": "p", "到期月份(週別)": "e", "成交時間": "t",
                            "成交價格": "px", "成交數量(B+S)": "q", "開盤集合競價": "auction"})
    for c in ("d", "p", "e", "t", "auction"):
        df[c] = df[c].str.strip()
    out = {}
    for prod in PRODUCTS:
        x = df[(df["p"] == prod) & df["e"].str.fullmatch(r"\d{6}")].copy()       # 只要月合約（排除週、價差）
        if x.empty:
            continue
        x["px"] = pd.to_numeric(x["px"], errors="coerce")
        x["q"] = pd.to_numeric(x["q"], errors="coerce") / 2                       # B+S 雙邊 → 單邊口數
        front = x.groupby("e")["q"].sum().idxmax()
        x = x[x["e"] == front].dropna(subset=["px"])
        x["ts"] = pd.to_datetime(x["d"] + x["t"].str.zfill(6), format="%Y%m%d%H%M%S")
        x = x.sort_values("ts", kind="stable")
        m = x.set_index("ts").resample("1min", label="left", closed="left")
        bar = pd.DataFrame({"open": m["px"].first(), "high": m["px"].max(), "low": m["px"].min(),
                            "close": m["px"].last(), "volume": m["q"].sum(), "ticks": m["px"].count()}).dropna(subset=["open"])
        hm = bar.index.hour * 100 + bar.index.minute
        bar["session"] = np.where((hm >= 845) & (hm < 1345), "day", "night")
        bar["expiry"] = front
        bar["trade_date"] = trade_date
        out[prod] = bar
    return out


def update_taifex(root: str = ROOT) -> list[str]:
    """抓期交所網站上還有、但本地還沒有的交易日，轉成 1 分 K 存檔；回傳新增的交易日。"""
    s = requests.Session()
    s.headers.update(UA)
    added = []
    for name in available_days(s):
        y, m, d = name[6:10], name[11:13], name[14:16]
        td = f"{y}-{m}-{d}"
        if all(os.path.exists(os.path.join(root, "taifex_1m", p, y, f"{td}.csv.gz")) for p in PRODUCTS):
            continue
        r = s.get(FILE_URL.format(name=name), timeout=120)
        r.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(r.content)) as z:
            text = z.read(z.namelist()[0]).decode("big5", errors="replace")
        bars = ticks_to_1m(text, td)
        for prod, bar in bars.items():
            path = os.path.join(root, "taifex_1m", prod, y, f"{td}.csv.gz")
            os.makedirs(os.path.dirname(path), exist_ok=True)
            bar.to_csv(path, compression="gzip")
        added.append(td)
        log.info("taifex 1m %s：%s", td, {p: len(b) for p, b in bars.items()})
        time.sleep(1.0)
    return added


def load_taifex_1m(prod: str = "TX", root: str = ROOT) -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(root, "taifex_1m", prod, "*", "*.csv.gz")))
    if not files:
        return pd.DataFrame()
    df = pd.concat([pd.read_csv(f, index_col=0, parse_dates=True) for f in files])
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df["raw_close"], df["raw_open"] = df["close"], df["open"]
    df["date"] = pd.to_datetime(df["trade_date"])
    # 換月：主力月份改變的那天第一根標記 roll（分 K 未做後復權，跳空會反映在換月那根，回測時以 roll 成本計）
    df["roll"] = df["expiry"].ne(df["expiry"].shift(1)) & df["expiry"].shift(1).notna()
    return df


def update_yahoo_intraday(root: str = ROOT) -> dict[str, int]:
    """Yahoo NQ 60 分（約 2 年）與 5 分（60 天）：與既有存檔合併後覆寫，讓歷史逐步延長。"""
    from .data import yahoo_bars
    out = {}
    for iv, rng in (("60m", "2y"), ("5m", "60d")):
        path = os.path.join(root, f"nq_{iv}.csv.gz")
        new = yahoo_bars("NQ=F", iv, rng=rng, use_cache=False)[["open", "high", "low", "close", "volume"]]
        if os.path.exists(path):
            old = pd.read_csv(path, index_col=0, parse_dates=True)
            new = pd.concat([old, new])
            new = new[~new.index.duplicated(keep="last")].sort_index()
        os.makedirs(root, exist_ok=True)
        new.to_csv(path, compression="gzip")
        out[iv] = len(new)
    return out


def load_nq_intraday(iv: str = "60m", root: str = ROOT) -> pd.DataFrame:
    path = os.path.join(root, f"nq_{iv}.csv.gz")
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    df.index = pd.to_datetime(df.index, utc=True)
    ny = df.index.tz_convert("America/New_York")
    # CME 交易日：美東 18:00 之後算隔天的交易日
    df["date"] = (ny + pd.Timedelta(hours=6)).tz_localize(None).normalize()
    df["raw_close"], df["raw_open"], df["roll"] = df["close"], df["open"], False
    return df


# =====================================================================
# 券商分 K（tools/masterlink_kbars.py 匯出的 CSV，放在 marketdata/broker/）
# =====================================================================
def assign_sessions(df: pd.DataFrame, trading_days: pd.DatetimeIndex) -> pd.DataFrame:
    """依台北時間標記 session 與期交所交易日：
      08:45–13:44 日盤 → 當天；15:00 之後夜盤 → 下一個交易日；00:00–05:00 夜盤 → 當天（或之後第一個交易日）。
    用期交所實際交易日曆判斷「下一個交易日」，避開假日。"""
    td = pd.DatetimeIndex(sorted(trading_days))
    t = df.index
    hm = t.hour * 100 + t.minute
    day = (hm >= 845) & (hm < 1345)
    cal = t.normalize()
    # 夜盤前半段（15:00 後）屬於「嚴格晚於當天」的第一個交易日；其餘屬於「當天或之後」的第一個交易日
    after_15 = hm >= 1500
    i = np.where(after_15, td.searchsorted(cal, side="right"), td.searchsorted(cal, side="left"))
    ok = i < len(td)
    out = df[ok].copy()
    out["session"] = np.where(day[ok], "day", "night")
    out["trade_date"] = td[i[ok]].strftime("%Y-%m-%d")
    return out


def load_broker_1m(prod: str = "TX", root: str = ROOT, trading_days: pd.DatetimeIndex | None = None) -> pd.DataFrame:
    """讀 marketdata/broker/{prod}*.csv（可多個檔，例如分段下載），去重後標記 session 與交易日。"""
    files = sorted(glob.glob(os.path.join(root, "broker", f"{prod}*.csv")))
    if not files:
        return pd.DataFrame()
    df = pd.concat([pd.read_csv(f) for f in files])
    df.index = pd.to_datetime(df["datetime"])
    df = df[["open", "high", "low", "close", "volume"]].astype(float)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    if trading_days is None:
        from .data import daily_bars
        trading_days = daily_bars("TX").index
    df = assign_sessions(df, trading_days)
    df["expiry"] = "broker"
    return df


def load_combined_1m(prod: str = "TX", root: str = ROOT) -> pd.DataFrame:
    """券商分 K（長歷史）＋ 期交所逐筆轉的 1 分 K（近期、官方）；同一分鐘兩邊都有時以期交所為準。"""
    tx = load_taifex_1m(prod, root)
    br = load_broker_1m(prod, root)
    if br.empty:
        return tx
    cols = ["open", "high", "low", "close", "volume", "session", "trade_date", "expiry"]
    both = pd.concat([br[cols], tx[cols] if len(tx) else br[cols].iloc[:0]])
    both = both[~both.index.duplicated(keep="last")].sort_index()          # 後者（期交所）優先
    both["raw_close"], both["raw_open"] = both["close"], both["open"]
    both["date"] = pd.to_datetime(both["trade_date"])
    both["roll"] = both["expiry"].ne(both["expiry"].shift(1)) & both["expiry"].shift(1).notna() & (both["expiry"] != "broker")
    return both
