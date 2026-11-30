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


# =====================================================================
# 成本感知最佳化器
# =====================================================================
def _solve_side(m, s2, x0, kap, gross, cap, lam):
    """
    單一方向（權重 ≥ 0）的最佳化，可分離 + 預算約束：
        max  Σ (m_i − ν) x_i − λ/2 Σ σ_i² x_i² − Σ κ_i |x_i − x0_i|,   0 ≤ x_i ≤ cap,  Σ x_i = gross
    給定拉格朗日乘數 ν，每個幣有封閉解（軟閾值）：
        x* = (m − ν)/(λσ²)；若 x* 落在 x0 ± κ/(λσ²) 內 → 不交易（維持 x0），否則往 x* 方向移動並扣掉帶寬
    再用二分法找 ν 使 Σ x = gross。
    """
    if len(m) == 0 or gross <= 0:
        return np.zeros(len(m))
    a = lam * s2
    band = kap / a

    def sol(nu):
        xs = (m - nu) / a
        x = np.where(xs > x0 + band, xs - band, np.where(xs < x0 - band, xs + band, x0))
        return np.clip(x, 0.0, cap)

    lo = m.min() - (a.max() * cap + kap.max()) * 4 - 1.0
    hi = m.max() + kap.max() + a.max() * x0.max() + 1.0
    if sol(lo).sum() <= gross:               # 名單太少、受上限限制，達不到預算
        return sol(lo)
    for _ in range(80):
        mid = (lo + hi) / 2
        if sol(mid).sum() > gross:
            lo = mid
        else:
            hi = mid
    return sol(hi)


def optimize_weights(sig: pd.Series, vol: pd.Series, adv: pd.Series, w0: pd.Series,
                     shortable: pd.Series | None, ic: float, cfg: Config) -> pd.Series:
    """
    預期報酬 μ_i = IC × σ_i,H × z_i（Grinold 法則，σ_i,H 為 H 日波動）
    交易成本 κ_i = tc_mult × (手續費 + 半價差 + 衝擊)，衝擊以「交易 5% 權重」估計 → 流動性差的幣 κ 大、自然少交易
    風險項 λ 依 IC 自動縮放：IC 越低，不交易帶越寬（沒把握就少動）
    """
    sig = sig.dropna()
    idx = sig.index
    if len(idx) < 10:
        return pd.Series(0.0, index=idx)
    vol = vol.reindex(idx).fillna(vol.median()).clip(lower=0.01).values
    a = adv.reindex(idx).fillna(1e6).clip(lower=1e5).values
    w0 = w0.reindex(idx).fillna(0.0).values
    z = sig.values
    ic = max(ic, cfg.ic_floor)
    sH = vol * np.sqrt(cfg.horizon)
    mu = ic * sH * z
    kap = cfg.tc_mult * ((cfg.fee_bps + cfg.half_spread_bps) / 1e4
                         + cfg.impact_coef * np.sqrt(0.05 * cfg.capital / a))
    # λ：讓「波動中位數、z=2」的幣在沒有成本時剛好達到權重上限
    lam = ic * np.sqrt(cfg.horizon) * 2 / (np.median(vol) * cfg.max_weight)
    s2 = vol ** 2

    out = np.zeros(len(idx))
    out += _solve_side(mu, s2, np.clip(w0, 0, None), kap, cfg.long_gross, cfg.max_weight, lam)
    pct_adv = pd.Series(a).rank(pct=True).values
    ok = pct_adv >= 1 - cfg.short_liquidity_pct
    if shortable is not None:
        ok &= shortable.reindex(idx).fillna(False).astype(bool).values
    if ok.any():
        xs = _solve_side(-mu[ok], s2[ok], np.clip(-w0[ok], 0, None), kap[ok], cfg.short_gross, cfg.max_weight, lam)
        out[ok] -= xs
    # 不可空的幣若原本有空頭部位（例如永續下架）→ 平掉
    return pd.Series(out, index=idx)


def ex_ante_ic(ic: pd.Series | None, index: pd.DatetimeIndex, cfg: Config) -> pd.Series:
    """t 日可用的 IC 估計：只用標籤已實現（t − lag − H 之前）的每日 IC，取過去 ic_lookback 日平均。"""
    if ic is None or ic.empty:
        return pd.Series(cfg.ic_prior, index=index)
    s = ic.reindex(pd.date_range(ic.index.min(), index.max(), freq="D"))
    est = s.rolling(cfg.ic_lookback, min_periods=60).mean().shift(cfg.horizon + cfg.exec_lag)
    return est.reindex(index).fillna(cfg.ic_prior)


# =====================================================================
# BTC 永續 beta 對沖
# =====================================================================
def btc_betas(p: dict, cfg: Config) -> pd.DataFrame:
    """各幣對 BTC 的事前滾動 beta（只用當日及以前的報酬），並往 1 收縮。"""
    r = p["close"].pct_change(fill_method=None)
    b = r[cfg.hedge_symbol]
    w, mp = cfg.hedge_beta_window, cfg.hedge_beta_window // 2
    cov = r.mul(b, axis=0).rolling(w, min_periods=mp).mean() - \
        r.rolling(w, min_periods=mp).mean().mul(b.rolling(w, min_periods=mp).mean(), axis=0)
    beta = cov.div(b.rolling(w, min_periods=mp).var(ddof=0), axis=0)
    beta = (1 - cfg.hedge_beta_shrink) * beta + cfg.hedge_beta_shrink * 1.0
    beta[cfg.hedge_symbol] = 1.0
    return beta.fillna(1.0)


def apply_beta_hedge(targets: pd.DataFrame, p: dict, cfg: Config) -> pd.DataFrame:
    """在每個調倉日，把組合對 BTC 的淨 beta 用 BTC 永續部位抵銷：w_BTC += −hedge_ratio × Σ w_i β_i。

    對沖部位不受 max_weight 限制，也不計入多空 gross 預算；回測中它和一般部位一樣付手續費、衝擊與資金費率。
    """
    if cfg.beta_hedge == "none":
        return targets
    if cfg.hedge_symbol not in targets.columns:
        raise ValueError(f"找不到對沖標的 {cfg.hedge_symbol}")
    beta = btc_betas(p, cfg).reindex(index=targets.index, columns=targets.columns).fillna(1.0)
    port_beta = (targets * beta).sum(axis=1)
    out = targets.copy()
    out[cfg.hedge_symbol] -= cfg.hedge_ratio * port_beta
    out.attrs["port_beta_pre_hedge"] = port_beta
    return out


def build_targets(sig: pd.DataFrame, p: dict, cfg: Config, ic: pd.Series | None = None) -> pd.DataFrame:
    return apply_beta_hedge(_build_targets(sig, p, cfg, ic), p, cfg)


def _build_targets(sig: pd.DataFrame, p: dict, cfg: Config, ic: pd.Series | None = None) -> pd.DataFrame:
    """在每個調倉日產生目標權重（訊號日 index；回測時再位移 exec_lag）。"""
    r = p["close"].pct_change(fill_method=None)
    vol = r.rolling(20, min_periods=10).std()
    adv = p["quote_volume"].rolling(20, min_periods=10).mean()
    rebal_dates = sig.index[::cfg.rebalance_every]
    rows, prev = {}, None
    if cfg.portfolio_method == "optimizer":
        ic_hat = ex_ante_ic(ic, rebal_dates, cfg)
        close = p["close"]
        prev_d = None
        for d in rebal_dates:
            if prev is None:
                w0 = pd.Series(0.0, index=close.columns)
            else:   # 估計目前實際持倉：上期目標隨價格漂移
                g = (close.loc[d] / close.loc[prev_d]).reindex(prev.index).fillna(0.0)   # 下架 → 0
                w0 = prev * g
                w0 = w0 / (1 + (prev * (g - 1)).sum())
            sh = p["shortable"].loc[d] if "shortable" in p else None
            prev = rows[d] = optimize_weights(sig.loc[d], vol.loc[d], adv.loc[d], w0, sh, float(ic_hat.loc[d]), cfg)
            prev_d = d
        return pd.DataFrame(rows).T.reindex(columns=p["close"].columns).fillna(0.0)
    for d in rebal_dates:
        sh = p["shortable"].loc[d] if "shortable" in p else None
        prev = rows[d] = signal_to_weights(sig.loc[d], adv.loc[d], vol.loc[d], cfg, prev, sh)
    return pd.DataFrame(rows).T.reindex(columns=p["close"].columns).fillna(0.0)
