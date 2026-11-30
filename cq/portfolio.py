"""交易訊號判斷 + 多空不對稱組合建構。"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import Config


def smooth_signal(pred: pd.Series, cfg: Config) -> pd.DataFrame:
    """長表預測 → 寬表，再做 EMA 平滑（降低換手），並重新橫截面標準化。"""
    w = pred.unstack("symbol")
    if cfg.signal_smoothing > 1:
        w = w.ewm(span=cfg.signal_smoothing, min_periods=1).mean().where(w.notna())
    return w.sub(w.mean(axis=1), axis=0).div(w.std(axis=1) + 1e-12, axis=0)


def _cap_and_scale(w: pd.Series, gross: float, cap: float) -> pd.Series:
    """權重歸一到 gross，並迭代施加單一權重上限（超出部分按比例分給其餘未觸頂者）。"""
    if w.empty or w.sum() <= 0:
        return w * 0
    x = w.values.astype(float) / w.values.sum() * gross
    for _ in range(20):
        over = x > cap + 1e-12
        if not over.any():
            break
        excess = (x[over] - cap).sum()
        x[over] = cap
        free = x < cap - 1e-12
        if x[free].sum() <= 0:
            break
        x[free] += excess * x[free] / x[free].sum()
    return pd.Series(x, index=w.index)


def signal_to_weights(sig: pd.Series, adv: pd.Series, vol: pd.Series, cfg: Config,
                      prev: pd.Series | None = None, shortable: pd.Series | None = None) -> pd.Series:
    """
    單日訊號判斷：
      多頭：訊號前 long_quantile，且 z>0；權重 ∝ 訊號強度 / 波動（風險平價風味）
      空頭：只從流動性前 short_liquidity_pct 挑訊號最差的 short_quantile，且 z<0；權重 ∝ 1/波動
      多空總曝險不對稱：long_gross vs short_gross
    """
    sig = sig.dropna()
    out = pd.Series(0.0, index=sig.index)
    n = len(sig)
    if n < 10:
        return out
    vol = vol.reindex(sig.index).fillna(vol.median()).clip(lower=0.01)

    pct = sig.rank(pct=True)
    prev = prev.reindex(sig.index).fillna(0) if prev is not None else pd.Series(0.0, index=sig.index)
    n_long = max(1, int(round(n * cfg.long_quantile)))
    longs = sig.nlargest(n_long)
    keep = sig[(prev > 0) & (pct >= 1 - cfg.long_quantile - cfg.hold_buffer)]   # 緩衝帶續抱
    longs = pd.concat([longs, keep[~keep.index.isin(longs.index)]])
    longs = longs[longs > 0]
    wl = _cap_and_scale(longs / vol[longs.index], cfg.long_gross, cfg.max_weight)

    liquid = adv.reindex(sig.index).rank(pct=True) >= (1 - cfg.short_liquidity_pct)
    if shortable is not None:
        liquid &= shortable.reindex(sig.index).fillna(False).astype(bool)
    pool = sig[liquid]
    n_short = max(1, int(round(n * cfg.short_quantile)))
    shorts = pool.nsmallest(n_short)
    keep = pool[(prev.reindex(pool.index) < 0) & (pct.reindex(pool.index) <= cfg.short_quantile + cfg.hold_buffer)]
    shorts = pd.concat([shorts, keep[~keep.index.isin(shorts.index)]])
    shorts = shorts[shorts < 0]
    ws = _cap_and_scale(1.0 / vol[shorts.index], cfg.short_gross, cfg.max_weight)

    out[wl.index] += wl
    out[ws.index] -= ws
    return out


def build_targets(sig: pd.DataFrame, p: dict, cfg: Config) -> pd.DataFrame:
    """在每個調倉日產生目標權重（訊號日 index；回測時再位移 exec_lag）。"""
    r = p["close"].pct_change(fill_method=None)
    vol = r.rolling(20, min_periods=10).std()
    adv = p["quote_volume"].rolling(20, min_periods=10).mean()
    rebal_dates = sig.index[::cfg.rebalance_every]
    rows, prev = {}, None
    for d in rebal_dates:
        sh = p["shortable"].loc[d] if "shortable" in p else None
        prev = rows[d] = signal_to_weights(sig.loc[d], adv.loc[d], vol.loc[d], cfg, prev, sh)
    return pd.DataFrame(rows).T.reindex(columns=p["close"].columns).fillna(0.0)
