"""數據層：Binance API 串接、快取、合成數據、清洗與幣池建構。

輸出統一格式 `Panel`：dict[str, DataFrame]，每個 DataFrame 為 index=日期、columns=幣種 的寬表。
欄位：open, high, low, close, volume, quote_volume, funding（日資金費率，小數）
"""
from __future__ import annotations

import logging
import os
import time
from typing import Dict

import numpy as np
import pandas as pd
import requests

from .config import Config

log = logging.getLogger(__name__)
Panel = Dict[str, pd.DataFrame]

STABLES = {"USDC", "BUSD", "TUSD", "FDUSD", "DAI", "USDP", "USDD", "PYUSD", "EUR", "AEUR",
           "UST", "USTC", "PAX", "SUSD", "GUSD", "USD1", "XUSD", "BFUSD", "EURI", "WBTC", "WBETH",
           # 2025 起新增的穩定幣與法幣
           "USDE", "USDS", "USD0", "RLUSD", "U", "EURC", "FRAX", "LUSD", "GBP", "AUD", "BRL", "TRY"}
COMMODITY = {"PAXG", "XAUT"}          # 黃金代幣：低波動來自黃金本身，會被低波動因子誤選
LEVERAGED_SUFFIX = ("UP", "DOWN", "BULL", "BEAR")


# =====================================================================
# Binance REST 客戶端（公開端點，無需金鑰）
# =====================================================================
class BinanceClient:
    def __init__(self, cfg: Config, timeout: int = 15, max_retries: int = 5):
        self.cfg = cfg
        self.timeout = timeout
        self.max_retries = max_retries
        self.s = requests.Session()

    def _get(self, base: str, path: str, params: dict | None = None):
        url = base + path
        for i in range(self.max_retries):
            try:
                r = self.s.get(url, params=params, timeout=self.timeout)
                if r.status_code in (418, 429):            # 被限流：依 Retry-After 退避
                    wait = int(r.headers.get("Retry-After", 2 ** i))
                    log.warning("rate limited, sleep %ss", wait)
                    time.sleep(wait)
                    continue
                r.raise_for_status()
                # 依權重用量放慢速度，避免觸發 IP ban
                used = int(r.headers.get("x-mbx-used-weight-1m", 0))
                if used > 1000:
                    time.sleep(5)
                return r.json()
            except requests.RequestException as e:
                if i == self.max_retries - 1:
                    raise
                log.warning("GET %s failed (%s), retry %d", path, e, i + 1)
                time.sleep(2 ** i)

    # ---- 幣池 ----
    def top_symbols(self, n: int, quote: str = "USDT") -> list[str]:
        info = self._get(self.cfg.spot_base_url, "/api/v3/exchangeInfo")
        trading = {s["symbol"] for s in info["symbols"]
                   if s["status"] == "TRADING" and s["quoteAsset"] == quote}
        tick = self._get(self.cfg.spot_base_url, "/api/v3/ticker/24hr")
        rows = []
        for t in tick:
            sym = t["symbol"]
            if sym not in trading:
                continue
            base = sym[: -len(quote)]
            if base in STABLES or base.endswith(LEVERAGED_SUFFIX):
                continue
            rows.append((sym, float(t["quoteVolume"])))
        rows.sort(key=lambda x: -x[1])
        return [s for s, _ in rows[:n]]

    # ---- K 線（自動分頁） ----
    def klines(self, symbol: str, start: str, end: str | None, interval: str = "1d") -> pd.DataFrame:
        start_ms = int(pd.Timestamp(start, tz="UTC").timestamp() * 1000)
        end_ms = int((pd.Timestamp(end, tz="UTC") if end else pd.Timestamp.now(tz="UTC")).timestamp() * 1000)
        out = []
        while start_ms < end_ms:
            batch = self._get(self.cfg.spot_base_url, "/api/v3/klines", dict(
                symbol=symbol, interval=interval, startTime=start_ms, endTime=end_ms, limit=1000))
            if not batch:
                break
            out.extend(batch)
            start_ms = batch[-1][0] + 1
            if len(batch) < 1000:
                break
        cols = ["open_time", "open", "high", "low", "close", "volume", "close_time",
                "quote_volume", "trades", "tb_base", "tb_quote", "ignore"]
        df = pd.DataFrame(out, columns=cols)
        if df.empty:
            return df
        df["date"] = pd.to_datetime(df["open_time"], unit="ms").dt.normalize()
        num = ["open", "high", "low", "close", "volume", "quote_volume"]
        df[num] = df[num].astype(float)
        # 丟掉尚未收盤的最後一根
        df = df[df["close_time"] < int(time.time() * 1000)]
        return df.set_index("date")[num]

    # ---- 永續資金費率（每 8h 一筆 → 日加總） ----
    def funding(self, symbol: str, start: str, end: str | None) -> pd.Series:
        start_ms = int(pd.Timestamp(start, tz="UTC").timestamp() * 1000)
        end_ms = int((pd.Timestamp(end, tz="UTC") if end else pd.Timestamp.now(tz="UTC")).timestamp() * 1000)
        out = []
        try:
            while start_ms < end_ms:
                batch = self._get(self.cfg.futures_base_url, "/fapi/v1/fundingRate", dict(
                    symbol=symbol, startTime=start_ms, endTime=end_ms, limit=1000))
                if not batch:
                    break
                out.extend(batch)
                start_ms = batch[-1]["fundingTime"] + 1
                if len(batch) < 1000:
                    break
        except requests.HTTPError:
            return pd.Series(dtype=float)   # 該幣沒有永續合約
        if not out:
            return pd.Series(dtype=float)
        df = pd.DataFrame(out)
        df["date"] = pd.to_datetime(df["fundingTime"], unit="ms").dt.normalize()
        return df.groupby("date")["fundingRate"].apply(lambda x: x.astype(float).sum())


def load_binance(cfg: Config) -> Panel:
    os.makedirs(cfg.cache_dir, exist_ok=True)
    cli = BinanceClient(cfg)
    symbols = cli.top_symbols(cfg.n_symbols, cfg.quote)
    log.info("universe (%d): %s", len(symbols), ", ".join(symbols))
    frames, funds = {}, {}
    for sym in symbols:
        kpath = os.path.join(cfg.cache_dir, f"{sym}_1d.csv")
        fpath = os.path.join(cfg.cache_dir, f"{sym}_funding.csv")
        if os.path.exists(kpath) and time.time() - os.path.getmtime(kpath) < 12 * 3600:
            k = pd.read_csv(kpath, index_col=0, parse_dates=True)
        else:
            k = cli.klines(sym, cfg.start, cfg.end)
            k.to_csv(kpath)
        if os.path.exists(fpath) and time.time() - os.path.getmtime(fpath) < 12 * 3600:
            f = pd.read_csv(fpath, index_col=0, parse_dates=True).iloc[:, 0]
        else:
            f = cli.funding(sym, cfg.start, cfg.end)
            f.rename("funding").to_csv(fpath)
        frames[sym], funds[sym] = k, f
        log.info("  %-12s %5d bars, %5d funding days", sym, len(k), len(f))
    panel = {c: pd.DataFrame({s: d[c] for s, d in frames.items() if not d.empty})
             for c in ["open", "high", "low", "close", "volume", "quote_volume"]}
    panel["funding"] = pd.DataFrame(funds).reindex_like(panel["close"])
    return panel


# =====================================================================
# 合成數據（無網路時用來驗證整條管線；內嵌弱可預測性）
# =====================================================================
def load_synthetic(cfg: Config) -> Panel:
    rng = np.random.default_rng(cfg.seed)
    end = pd.Timestamp(cfg.end) if cfg.end else pd.Timestamp("2026-11-29")
    dates = pd.date_range(cfg.start, end, freq="D")
    T, N = len(dates), cfg.n_synthetic
    syms = ["BTCUSDT", "ETHUSDT"] + [f"ALT{i:02d}USDT" for i in range(N - 2)]

    beta = np.r_[1.0, 1.1, rng.uniform(0.8, 1.6, N - 2)]
    idio = np.r_[0.0, 0.015, rng.uniform(0.025, 0.06, N - 2)]
    adv = np.r_[2e9, 1e9, np.exp(rng.uniform(np.log(5e6), np.log(5e8), N - 2))]
    listing = np.r_[0, 0, rng.integers(0, int(T * 0.6), N - 2)]
    # 約 35% 的山寨幣會在上市後某時點下架；下架前 90 天走弱、成交額萎縮（真實市場的典型路徑）
    delist = np.full(N, T + 1)
    dmask = np.r_[False, False, rng.random(N - 2) < 0.35]
    delist[dmask] = np.minimum(listing[dmask] + rng.integers(200, T, dmask.sum()), T + 1)
    days_left = lambda t: delist - t

    # 市場因子：GARCH(1,1) 波動 + t 分佈
    m = np.zeros(T)
    h = 0.03 ** 2
    for t in range(1, T):
        h = 1e-5 + 0.08 * m[t - 1] ** 2 + 0.9 * h
        m[t] = 0.0002 + np.sqrt(h) * rng.standard_t(4) / np.sqrt(2)

    ret = np.full((T, N), np.nan)
    for t in range(T):
        live = (listing <= t) & (t < delist)
        eps = rng.standard_t(4, N) / np.sqrt(2) * idio
        alpha = np.zeros(N)
        if t > 30:
            past = ret[max(0, t - 30):t]
            import warnings; warnings.filterwarnings("ignore", category=RuntimeWarning)
            mom = np.nansum(past[:-3], axis=0)                # 30d 動量（跳過最近 3 天）
            rev = np.nansum(past[-2:], axis=0)                 # 短期反轉
            vol = np.nanstd(past, axis=0) + 1e-9
            z = lambda x: (x - np.nanmean(x[live])) / (np.nanstd(x[live]) + 1e-9)
            alpha = np.nan_to_num(idio * (0.04 * z(mom) - 0.05 * z(rev / vol) - 0.03 * z(vol)))
        decay = np.where((days_left(t) <= 90) & (days_left(t) > 0), -0.006, 0.0)   # 下架前的持續失血
        r = beta * m[t] + alpha + eps + decay
        r[~live] = np.nan
        ret[t] = np.clip(r, -0.6, 1.5)

    close = 100 * np.exp(np.nancumsum(np.nan_to_num(ret), axis=0))
    close[np.isnan(ret)] = np.nan
    close = pd.DataFrame(close, index=dates, columns=syms)
    rr = close.pct_change()
    openp = close.shift(1) * (1 + rng.normal(0, 0.002, (T, N)))
    rng_hl = np.abs(rr.values) + np.abs(rng.normal(0, 0.015, (T, N)))
    high = np.maximum(close, openp) * (1 + rng_hl * rng.uniform(0.1, 0.6, (T, N)))
    low = np.minimum(close, openp) * (1 - rng_hl * rng.uniform(0.1, 0.6, (T, N)))
    fade = np.clip((delist[None, :] - np.arange(T)[:, None]) / 180, 0.05, 1.0)       # 下架前成交額萎縮
    qv = adv * fade * np.exp(rng.normal(0, 0.35, (T, N))) * (1 + 8 * np.abs(np.nan_to_num(rr.values)))
    qv = pd.DataFrame(qv, index=dates, columns=syms).where(close.notna())
    mom7 = close.pct_change(7)
    funding = (0.0003 + 0.002 * mom7.clip(-0.5, 0.5) + rng.normal(0, 0.0002, (T, N))).where(close.notna())
    perp_start = listing + rng.integers(0, 120, N)                                    # 永續晚於現貨上線；約 25% 從未有永續
    has_perp = (np.arange(T)[:, None] >= perp_start[None, :]) & (rng.random(N) > 0.25)[None, :]
    has_perp[:, :2] = True
    funding = funding.where(has_perp)
    return dict(open=openp.where(close.notna()), high=pd.DataFrame(high, index=dates, columns=syms),
                low=pd.DataFrame(low, index=dates, columns=syms), close=close,
                volume=qv / close, quote_volume=qv, funding=funding)


# =====================================================================
# 清洗與幣池
# =====================================================================
def clean_panel(panel: Panel, cfg: Config) -> Panel:
    close = panel["close"].sort_index()
    idx = pd.date_range(close.index.min(), close.index.max(), freq="D")
    p = {k: v.sort_index().reindex(idx) for k, v in panel.items()}
    # 原始資金費率是否存在 = 當時是否有永續合約可放空（必須在補值前記錄）
    p["has_perp"] = p["funding"].notna()
    # 資金費率月檔要到月底才產生 → 最後一筆資金費率之後的日子，沿用最後狀態（仍有永續），
    # 費率以各幣最近 30 日平均估計；否則最近一個月會被誤判為「沒有永續、不能空、不付費率」
    has_f = p["funding"].notna().any(axis=1)
    if has_f.any():
        lf = has_f[has_f].index.max()
        tail = p["funding"].index > lf
        if tail.any():
            p["has_perp"].loc[tail] = p["has_perp"].loc[lf].values
            est = p["funding"].loc[:lf].tail(30).mean()
            p["funding"].loc[tail] = np.where(p["has_perp"].loc[tail], est.values, np.nan)
            log.info("funding: %s 之後 %d 天沿用最後永續狀態，費率以 30 日均值估計", lf.date(), int(tail.sum()))
    # 當天是否真的有成交（補值前記錄）；沒成交的日子不能進幣池，補出來的價格也就不會被拿去交易
    p["traded"] = p["close"].notna()
    # 異常值：只用當天資訊判定（價格須為正、收盤價須落在當日高低價之間）。
    # 不可用「隔天是否回落」判斷尖刺 —— 那是未來資訊（tests/test_no_lookahead.py 會抓）。
    # 也不能直接刪掉所有暴跌：LUNA 這類真實崩盤正是倖存者偏差要保留的資訊。
    c, hi, lo = p["close"], p["high"], p["low"]
    bad = (c <= 0) | (c > hi * 1.001) | (c < lo * 0.999)
    if bad.values.sum():
        log.warning("remove %d bad ticks (same-day inconsistency)", int(bad.values.sum()))
        for k in ["open", "high", "low", "close"]:
            p[k] = p[k].mask(bad)
        p["traded"] &= ~bad
    # 價格：缺口一律往前補最多 3 天（只用過去資訊）。不能用 limit_area="inside" ——
    # 那樣「今天補不補」取決於之後是否恢復交易，是未來資訊。下架後的 3 天補值因為 traded=False 不會入池。
    for k in ["open", "high", "low", "close"]:
        p[k] = p[k].ffill(limit=3)
    for k in ["volume", "quote_volume"]:
        p[k] = p[k].fillna(0).where(p["close"].notna())
    # 沒有永續合約的幣只能用現貨持有（且不能放空）→ 不付資金費率
    # （REST 來源若是取資料失敗而非真的沒有永續，可改用 default_funding_bps_day 保守估計）
    p["funding"] = p["funding"].fillna(0.0).where(p["close"].notna())
    return p


def build_universe(p: Panel, cfg: Config) -> pd.DataFrame:
    """
    每日可交易幣池（point-in-time）：
      1. 基本條件（每日判定）：上市滿 min_history 天、20 日平均成交額 ≥ 門檻、當日有價格
      2. 排名（每月月底判定，次月生效）：符合條件者依 30 日平均成交額取前 universe_size 名
    全程只用當時已知資訊；之後才下架的幣在下架前照樣會被選入。
    """
    close = p["close"]
    age = close.notna().cumsum()
    adv20 = p["quote_volume"].rolling(20, min_periods=10).mean()
    adv30 = p["quote_volume"].rolling(30, min_periods=15).mean()
    base = (age >= cfg.min_history) & (adv20 >= cfg.min_dollar_vol) & close.notna()
    if "traded" in p:
        base &= p["traded"]                     # 當天沒有實際成交（補值日）不入池
    # 排除掛鉤資產：名單（穩定幣、法幣、黃金代幣）＋ 數據判定（60 日波動過低，攔截名單外的新穩定幣）
    q = cfg.quote
    names = [c.split("~")[0] for c in close.columns]
    pegged_name = pd.Series([n.endswith(q) and n[: -len(q)] in (STABLES | COMMODITY) for n in names], index=close.columns)
    vol60 = close.pct_change(fill_method=None).rolling(60, min_periods=30).std()
    base &= ~pegged_name.values[None, :] & ~(vol60 < cfg.min_vol)

    if cfg.universe_mode == "survivor":
        # 舊做法（有偏）：只看「今天還活著」的幣，依最近 30 日成交額取前 N，再套到整段歷史
        alive = close.iloc[-1].notna()
        top = adv30.iloc[-1][alive].nlargest(cfg.universe_size).index
        return base & pd.DataFrame(close.columns.isin(top)[None, :].repeat(len(close), 0),
                                   index=close.index, columns=close.columns)

    rank = adv30.where(base).rank(axis=1, ascending=False)
    if cfg.universe_reconstitute:
        ends = rank.resample(cfg.universe_reconstitute).last().index      # 各期期末
        ends = rank.index[rank.index.isin(ends)]
        member = (rank.loc[ends] <= cfg.universe_size)
        member = member.reindex(rank.index).shift(1).ffill()              # 次日起生效
        member = member.fillna(False).astype(bool)
    else:
        member = rank <= cfg.universe_size
    return base & member


def load_data(cfg: Config, allow_lockbox: bool = False) -> tuple[Panel, pd.DataFrame]:
    """allow_lockbox=False（研究模式預設）時，截掉 lockbox_start 之後的數據。只有 signal 與 lockbox 模式可以看。"""
    if cfg.source == "binance_archive":
        from .archive import load_binance_archive
        raw = load_binance_archive(cfg, STABLES, LEVERAGED_SUFFIX)
    elif cfg.source == "binance":
        if cfg.universe_mode == "pit":
            log.warning("REST 來源只含現存幣種，仍有倖存者偏差；回測請用 --source binance_archive")
        raw = load_binance(cfg)
    elif cfg.source == "synthetic":
        log.warning("使用合成數據：結果僅供驗證管線，不代表真實績效")
        raw = load_synthetic(cfg)
    else:
        raise ValueError(cfg.source)
    if cfg.lockbox_start and not allow_lockbox:
        cut = pd.Timestamp(cfg.lockbox_start)
        n_hidden = int((raw["close"].index >= cut).sum())
        raw = {k: v.loc[v.index < cut] for k, v in raw.items()}
        log.info("lock-box: %s 起的數據已隱藏（%d 天）", cut.date(), n_hidden)
    p = clean_panel(raw, cfg)
    uni = build_universe(p, cfg)
    p["shortable"] = p["has_perp"] if cfg.short_requires_perp else p["close"].notna()
    ever = uni.any()
    delisted = ever & p["close"].iloc[-1].isna()
    log.info("panel %s ~ %s, %d symbols, avg universe size %.1f, ever in universe %d (of which delisted %d), mode=%s",
             p["close"].index[0].date(), p["close"].index[-1].date(), p["close"].shape[1],
             uni.sum(axis=1).mean(), int(ever.sum()), int(delisted.sum()), cfg.universe_mode)
    return p, uni
