"""Binance 公開歷史數據庫（data.binance.vision）— 含已下架幣種，用來消除倖存者偏差。

REST API 只認得「現在還在交易」的幣，已下架的會回 Invalid symbol；
歷史數據庫則保留所有曾經上架過的交易對，包括 LUNA、FTT 這類崩盤後下架的幣。

結構：
  data/spot/monthly/klines/{SYM}/1d/{SYM}-1d-YYYY-MM.zip        已完結月份
  data/spot/daily/klines/{SYM}/1d/{SYM}-1d-YYYY-MM-DD.zip       本月（月檔尚未產生）
  data/futures/um/monthly/fundingRate/{SYM}/...-YYYY-MM.zip     永續資金費率（同時代表「當時有永續可放空」）
"""
from __future__ import annotations

import io
import logging
import os
import re
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests

from .config import Config

log = logging.getLogger(__name__)
KCOLS = ["open_time", "open", "high", "low", "close", "volume", "close_time",
         "quote_volume", "trades", "tb_base", "tb_quote", "ignore"]


def daily_fill_months(last_m, cur: pd.Timestamp, end: pd.Timestamp) -> list[pd.Timestamp]:
    """月檔之後需要用日檔補的月份。
    Binance 的上個月月檔要到月初幾天後才發布：12 月初最新月檔可能還是 10 月 → 11 月與 12 月都要用日檔補。
    （舊版只在「最新月檔在最近 2 個月內」才補，一跨月就整段沒補，2026-12 紙上交易因此停在 10/31。）
    最新月檔超過 3 個月前的幣視為已下架，不補（避免對每個下架幣逐月查詢）。"""
    if last_m is None or last_m < cur - pd.offsets.MonthBegin(3) or end < cur - pd.Timedelta(days=40):
        return []
    out, m0 = [], last_m + pd.offsets.MonthBegin(1)
    while m0 <= min(end, cur):
        out.append(m0)
        m0 += pd.offsets.MonthBegin(1)
    return out


class ArchiveClient:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.base = cfg.archive_base.rstrip("/")
        self.cache = os.path.join(cfg.cache_dir, "archive")
        self.s = requests.Session()
        adapter = requests.adapters.HTTPAdapter(pool_connections=cfg.archive_workers,
                                                pool_maxsize=cfg.archive_workers)
        self.s.mount("https://", adapter)

    # ---------------- HTTP ----------------
    def _get(self, url: str, params: dict | None = None, ok404: bool = False) -> bytes | None:
        for i in range(5):
            try:
                r = self.s.get(url, params=params, timeout=30)
                if r.status_code == 404 and ok404:
                    return None
                if r.status_code in (429, 503):
                    time.sleep(2 ** i)
                    continue
                r.raise_for_status()
                return r.content
            except requests.RequestException as e:
                if i == 4:
                    raise
                log.debug("GET %s failed (%s), retry", url, e)
                time.sleep(2 ** i)

    def list_prefix(self, prefix: str, delimiter: bool = False) -> list[str]:
        """S3 ListObjects（v1）自動翻頁。delimiter=True 回傳子目錄，否則回傳檔案 key。"""
        out, marker = [], ""
        while True:
            params = {"prefix": prefix, "marker": marker}
            if delimiter:
                params["delimiter"] = "/"
            xml = self._get(self.base, params).decode()
            tag = "Prefix" if delimiter else "Key"
            body = xml.split("<CommonPrefixes>", 1)[-1] if delimiter else xml
            items = re.findall(rf"<{tag}>([^<]+)</{tag}>", body)
            out += [x for x in items if x != prefix]
            if "<IsTruncated>true</IsTruncated>" not in xml:
                return out
            nm = re.search(r"<NextMarker>([^<]+)</NextMarker>", xml)
            marker = nm.group(1) if nm else items[-1]

    def fetch_zip_csv(self, key: str, immutable: bool = True) -> pd.DataFrame | None:
        """下載 zip 並解析其中唯一的 CSV。已完結月份的檔案永久快取。"""
        path = os.path.join(self.cache, key)
        if immutable and os.path.exists(path):
            raw = open(path, "rb").read()
        else:
            raw = self._get(f"{self.base}/{key}", ok404=True)
            if raw is None:
                return None
            if immutable:
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path, "wb") as fh:
                    fh.write(raw)
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            txt = z.read(z.namelist()[0]).decode()
        if not txt.strip():
            return None
        first = txt.split(",", 1)[0]
        header = 0 if not first.strip().lstrip("-").isdigit() else None
        return pd.read_csv(io.StringIO(txt), header=header)

    # ---------------- 幣種清單 ----------------
    def all_symbols(self, quote: str, exclude: set, bad_suffix: tuple) -> list[str]:
        """所有曾經上架過的 {X}{quote} 現貨交易對（含已下架）。"""
        cache = os.path.join(self.cache, f"symbols_{quote}.txt")
        if os.path.exists(cache) and time.time() - os.path.getmtime(cache) < 24 * 3600:
            return open(cache).read().split()
        dirs = self.list_prefix("data/spot/monthly/klines/", delimiter=True)
        syms = sorted({d.rstrip("/").split("/")[-1] for d in dirs})
        syms = [s for s in syms if s.endswith(quote)
                and s[: -len(quote)] not in exclude and not s[: -len(quote)].endswith(bad_suffix)]
        os.makedirs(self.cache, exist_ok=True)
        open(cache, "w").write("\n".join(syms))
        return syms

    def futures_symbols(self) -> set[str]:
        cache = os.path.join(self.cache, "futures_um_symbols.txt")
        if os.path.exists(cache) and time.time() - os.path.getmtime(cache) < 24 * 3600:
            return set(open(cache).read().split())
        dirs = self.list_prefix("data/futures/um/monthly/fundingRate/", delimiter=True)
        syms = {d.rstrip("/").split("/")[-1] for d in dirs}
        os.makedirs(self.cache, exist_ok=True)
        open(cache, "w").write("\n".join(sorted(syms)))
        return syms

    @staticmethod
    def perp_candidates(spot_sym: str, quote: str, fut: set[str]) -> list[str]:
        """現貨 → 永續代號對應（依優先序）：BTCUSDT、1000PEPEUSDT、1000000MOGUSDT、1MBABYDOGEUSDT、LUNA2USDT"""
        b = spot_sym[: -len(quote)]
        cands = [b, f"1000{b}", f"1000000{b}", f"1M{b}", f"{b}2"]
        return [c + quote for c in cands if c + quote in fut]

    # ---------------- 單一幣種 ----------------
    def symbol_klines(self, sym: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        keys = [k for k in self.list_prefix(f"data/spot/monthly/klines/{sym}/1d/") if k.endswith(".zip")]
        months = {k: pd.Timestamp(k[-11:-4] + "-01") for k in keys}
        keys = [k for k, m in months.items() if start - pd.offsets.MonthBegin(1) <= m <= end]
        frames = [self.fetch_zip_csv(k) for k in keys]
        # 月檔最後一個月之後的天數：用日檔補（可能不只當月，見 daily_fill_months）
        last_m = max(months.values()) if months else None
        cur = pd.Timestamp.utcnow().tz_localize(None).normalize()
        for m0 in daily_fill_months(last_m, cur, end):
            if True:
                pre = f"data/spot/daily/klines/{sym}/1d/{sym}-1d-{m0:%Y-%m}"
                for k in self.list_prefix(pre):
                    if k.endswith(".zip"):
                        frames.append(self.fetch_zip_csv(k, immutable=True))
        frames = [f for f in frames if f is not None and len(f)]
        if not frames:
            return pd.DataFrame()
        df = pd.concat(frames, ignore_index=True).iloc[:, :12]
        df.columns = KCOLS
        t = df["open_time"].astype("int64")
        t = np.where(t > 1e14, t // 1000, t)          # 2025 起現貨時間戳改為微秒
        df["date"] = pd.to_datetime(t, unit="ms").normalize()
        num = ["open", "high", "low", "close", "volume", "quote_volume"]
        df[num] = df[num].astype(float)
        df = df.drop_duplicates("date").set_index("date").sort_index()
        return df.loc[(df.index >= start) & (df.index <= end), num]

    def symbol_funding(self, sym: str, start: pd.Timestamp, end: pd.Timestamp,
                       perps: list[str] | None = None) -> pd.Series:
        """資金費率；perps 給定時依序合併多個對應的永續代號（先者優先）。"""
        if perps is not None:
            out = pd.Series(dtype=float, index=pd.DatetimeIndex([]))
            for ps in perps:
                out = out.combine_first(self.symbol_funding(ps, start, end))
            return out
        keys = [k for k in self.list_prefix(f"data/futures/um/monthly/fundingRate/{sym}/") if k.endswith(".zip")]
        keys = [k for k in keys if start - pd.offsets.MonthBegin(1) <= pd.Timestamp(k[-11:-4] + "-01") <= end]
        frames = [self.fetch_zip_csv(k) for k in keys]
        frames = [f for f in frames if f is not None and len(f)]
        if not frames:
            return pd.Series(dtype=float)
        df = pd.concat(frames, ignore_index=True)
        tcol = "calc_time" if "calc_time" in df.columns else df.columns[0]
        rcol = "last_funding_rate" if "last_funding_rate" in df.columns else df.columns[-1]
        df["date"] = pd.to_datetime(df[tcol].astype("int64"), unit="ms").dt.normalize()
        return df.groupby("date")[rcol].sum().astype(float)


def split_reused_tickers(sym: str, k: pd.DataFrame, f: pd.Series, max_gap: int) -> dict:
    """同一代號中斷超過 max_gap 天後又出現 → 視為不同資產（例：LUNA 崩盤後代號給了 Terra 2.0）。

    最後一段保留原代號（與現在交易所一致），較早的段落命名為 SYM~1、SYM~2…
    """
    if k.empty:
        return {}
    gap = k.index.to_series().diff().dt.days.fillna(1)
    seg_id = (gap > max_gap).cumsum()
    n = int(seg_id.iloc[-1])
    out = {}
    for i, g in k.groupby(seg_id.values):
        name = sym if i == n else f"{sym}~{i + 1}"
        ff = f[(f.index >= g.index[0]) & (f.index <= g.index[-1])] if len(f) else pd.Series(dtype=float)
        out[name] = (g, ff)
    if n:
        log.info("archive: %s split into %d segments (ticker reused after gap)", sym, n + 1)
    return out


def load_binance_archive(cfg: Config, exclude: set, bad_suffix: tuple) -> dict:
    """抓所有曾上架的 USDT 現貨（含已下架）+ 永續資金費率。首次約需數十分鐘，之後走快取。"""
    cli = ArchiveClient(cfg)
    start = pd.Timestamp(cfg.start)
    end = pd.Timestamp(cfg.end) if cfg.end else pd.Timestamp.utcnow().tz_localize(None).normalize()
    syms = cli.all_symbols(cfg.quote, exclude, bad_suffix)
    fut = cli.futures_symbols()
    if cfg.archive_max_symbols:
        syms = syms[: cfg.archive_max_symbols]
    log.info("archive: %d %s symbols ever listed (incl. delisted)", len(syms), cfg.quote)

    pcache = os.path.join(cfg.cache_dir, f"archive_panel_{cfg.quote}_{start:%Y%m%d}.pkl")
    if os.path.exists(pcache) and time.time() - os.path.getmtime(pcache) < 12 * 3600:
        cached = pd.read_pickle(pcache)
        lag = (pd.Timestamp.utcnow().tz_localize(None).normalize() - cached["close"].index.max()).days
        if lag <= 3:                                  # 快取數據落後超過 3 天 → 重建（避免沿用過期快取）
            log.info("archive: load panel cache %s", pcache)
            return cached
        log.warning("archive: panel cache 落後 %d 天，重建", lag)

    def one(sym):
        try:
            k = cli.symbol_klines(sym, start, end)
            if k.empty:
                return sym, k, pd.Series(dtype=float)
            perps = cli.perp_candidates(sym, cfg.quote, fut)
            return sym, k, cli.symbol_funding(sym, start, end, perps)
        except Exception as e:  # 單一幣種失敗不影響整體
            log.warning("archive %s failed: %s", sym, e)
            return sym, pd.DataFrame(), pd.Series(dtype=float)

    frames, funds = {}, {}
    with ThreadPoolExecutor(cfg.archive_workers) as ex:
        for i, (sym, k, f) in enumerate(ex.map(one, syms), 1):
            for name, (kk, ff) in split_reused_tickers(sym, k, f, cfg.ticker_reuse_gap).items():
                frames[name], funds[name] = kk, ff
            if i % 50 == 0 or i == len(syms):
                log.info("archive: %d/%d symbols done (%d with data in range)", i, len(syms), len(frames))

    panel = {c: pd.DataFrame({s: d[c] for s, d in frames.items()})
             for c in ["open", "high", "low", "close", "volume", "quote_volume"]}
    panel["funding"] = pd.DataFrame(funds).reindex(index=panel["close"].index, columns=panel["close"].columns)
    pd.to_pickle(panel, pcache)
    return panel
