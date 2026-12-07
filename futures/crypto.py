"""加密貨幣日 K（給同一套期貨策略用）：Binance 現貨日 K 當價格（2017-08 起，歷史比永續長），
永續資金費率當持倉成本（多單付正費率、空單收）。

- 日 K 以 UTC 00:00 切日；24/7 交易、沒有換月、沒有漲跌停。
- 資金費率：有永續資料的日子用實際值（當日三次加總）；永續上市前或尚未有月檔的日子用
  交易所預設的 0.01%/8 小時（每日 0.03%）——多單偏保守、空單偏樂觀，報告中註明。
"""
from __future__ import annotations

import os
import time

import pandas as pd

CACHE = os.path.join("data_cache", "futures")
DEFAULT_FUNDING_DAILY = 0.0003
PAIRS = {"BTC": "BTCUSDT", "ETH": "ETHUSDT"}


def crypto_bars(base: str = "BTC", use_cache: bool = True) -> pd.DataFrame:
    path = os.path.join(CACHE, f"crypto_{base}_1d.pkl")
    if use_cache and os.path.exists(path) and time.time() - os.path.getmtime(path) < 6 * 3600:
        return pd.read_pickle(path)
    from cq.archive import ArchiveClient
    from cq.config import Config
    cli = ArchiveClient(Config())
    sym = PAIRS[base]
    start, end = pd.Timestamp("2017-01-01"), pd.Timestamp.utcnow().tz_localize(None).normalize()
    k = cli.symbol_klines(sym, start, end)
    k = k[k.index < end]                                              # 今天的 K 還沒收完
    f = cli.symbol_funding(sym, start, end)
    df = k[["open", "high", "low", "close", "volume"]].copy()
    df["funding"] = f.reindex(df.index)
    df["funding_actual"] = df["funding"].notna()
    df["funding"] = df["funding"].fillna(DEFAULT_FUNDING_DAILY)
    for c in ("open", "high", "low", "close"):
        df["raw_" + c] = df[c]
    df["date"] = df.index
    df["roll"] = False
    os.makedirs(CACHE, exist_ok=True)
    df.to_pickle(path)
    return df
