"""因子層：原始因子計算 + 橫截面標準化 + 標籤。

所有因子在 t 日只使用 t 日收盤（含）以前的資訊。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import Config
from .data import Panel


def _rolling_beta(r: pd.DataFrame, m: pd.Series, w: int) -> pd.DataFrame:
    mp = min(w // 2, w)
    rm = r.mul(m, axis=0).rolling(w, min_periods=mp).mean()
    r_mean = r.rolling(w, min_periods=mp).mean()
    m_mean = m.rolling(w, min_periods=mp).mean()
    m_var = m.rolling(w, min_periods=mp).var(ddof=0)
    return (rm - r_mean.mul(m_mean, axis=0)).div(m_var, axis=0)


def compute_factors(p: Panel, uni: pd.DataFrame) -> dict[str, pd.DataFrame]:
    c, h, l, qv = p["close"], p["high"], p["low"], p["quote_volume"]
    r = c.pct_change(fill_method=None)
    logr = np.log(c).diff()
    # 市場報酬：幣池內等權
    mkt = r.where(uni.shift(1, fill_value=False)).mean(axis=1)

    f: dict[str, pd.DataFrame] = {}
    # --- 動量 / 反轉 ---
    f["mom_7"] = c / c.shift(7) - 1
    f["mom_30_skip3"] = c.shift(3) / c.shift(30) - 1
    f["mom_90_skip7"] = c.shift(7) / c.shift(90) - 1
    f["rev_1"] = -r
    f["rev_3_voladj"] = -(c / c.shift(3) - 1) / (r.rolling(20, min_periods=10).std() + 1e-9)
    f["dist_high_60"] = c / c.rolling(60, min_periods=30).max() - 1
    # --- 風險 / 分佈 ---
    f["vol_20"] = -r.rolling(20, min_periods=10).std()                       # 低波動異象（取負號）
    f["downvol_30"] = -r.clip(upper=0).rolling(30, min_periods=15).std()
    f["skew_30"] = -r.rolling(30, min_periods=15).skew()                     # 彩票偏好（高偏態未來差）
    f["max_ret_20"] = -r.rolling(20, min_periods=10).max()
    beta = _rolling_beta(r, mkt, 60)
    f["beta_60"] = -beta                                                      # 低 beta 異象
    resid = r - beta.mul(mkt, axis=0)
    f["idio_vol_60"] = -resid.rolling(60, min_periods=30).std()
    # --- 流動性 / 量價 ---
    f["size_adv30"] = -np.log(qv.rolling(30, min_periods=15).mean() + 1)     # 小市值（以成交額代理）
    f["amihud_20"] = (r.abs() / (qv + 1)).rolling(20, min_periods=10).mean() * 1e6
    f["vol_surge"] = np.log((qv.rolling(5).mean() + 1) / (qv.rolling(30, min_periods=15).mean() + 1))
    f["pv_corr_20"] = -logr.rolling(20, min_periods=10).corr(np.log(qv + 1).diff())
    f["close_loc_5"] = ((c - l) / (h - l + 1e-12)).rolling(5).mean()
    # --- 衍生品 ---
    f["funding_7"] = -p["funding"].rolling(7, min_periods=3).mean()          # 擁擠多頭 → 未來弱

    # 只保留幣池內的值
    return {k: v.replace([np.inf, -np.inf], np.nan).where(uni) for k, v in f.items()}


def cs_standardize(df: pd.DataFrame, n_mad: float = 5.0) -> pd.DataFrame:
    """橫截面：MAD 去極值 → z-score。"""
    med = df.median(axis=1)
    mad = (df.sub(med, axis=0)).abs().median(axis=1) * 1.4826
    lo, hi = med - n_mad * mad, med + n_mad * mad
    x = df.clip(lo, hi, axis=0)
    return x.sub(x.mean(axis=1), axis=0).div(x.std(axis=1) + 1e-12, axis=0)


def cs_rank_gauss(df: pd.DataFrame) -> pd.DataFrame:
    """橫截面百分位排名 → 標準常態分位數（對極端報酬穩健的標籤）。"""
    from scipy.stats import norm
    rk = df.rank(axis=1, pct=True)
    n = df.notna().sum(axis=1)
    rk = rk.sub(0.5 / n, axis=0)        # 避免 0/1
    return pd.DataFrame(norm.ppf(rk.clip(1e-4, 1 - 1e-4)), index=df.index, columns=df.columns).where(df.notna())


def terminal_close(close: pd.DataFrame, delist_cost: float) -> pd.DataFrame:
    """下架後的價格 = 最後成交價 ×(1 − 出場成本)。

    若直接留 NaN，持有期間內下架的樣本會被丟出訓練集與 IC 計算 → 模型從沒「看過」下架前的崩跌，
    這是標籤層面的倖存者偏差。
    """
    last = close.ffill()
    after = close.isna() & close.bfill().isna() & last.notna()      # 最後一筆有效價之後
    return close.where(~after, last * (1 - delist_cost))


def forward_return(close: pd.DataFrame, horizon: int, lag: int, delist_cost: float = 0.0) -> pd.DataFrame:
    """t 日訊號 → 於 t+lag 收盤建倉，持有至 t+lag+H 收盤的報酬（持有中下架者以出場價計）。"""
    exit_px = terminal_close(close, delist_cost)
    return exit_px.shift(-(lag + horizon)) / close.shift(-lag) - 1


def build_dataset(p: Panel, uni: pd.DataFrame, cfg: Config):
    """回傳長表 X (MultiIndex: date, symbol)、y（rank-gauss 標籤）、原始未來報酬。"""
    raw = compute_factors(p, uni)
    std = {k: cs_standardize(v) for k, v in raw.items()}
    fwd = forward_return(p["close"], cfg.horizon, cfg.exec_lag, cfg.delist_exit_cost).where(uni)
    y = cs_rank_gauss(fwd)

    X = pd.concat({k: v.stack(future_stack=True) for k, v in std.items()}, axis=1)
    X.index.names = ["date", "symbol"]
    in_uni = uni.stack(future_stack=True).reindex(X.index).fillna(False).astype(bool)
    X = X[in_uni]
    # 因子缺值過多的樣本丟棄，其餘以 0（橫截面中位）補
    X = X[X.notna().mean(axis=1) >= 0.7].fillna(0.0)
    y = y.stack(future_stack=True).reindex(X.index)
    fwd_l = fwd.stack(future_stack=True).reindex(X.index)
    return X, y, fwd_l, raw


def factor_correlation(X: pd.DataFrame, every: int = 7, thresh: float = 0.6):
    dates = X.index.get_level_values("date").unique()[::every]
    sub = X[X.index.get_level_values("date").isin(dates)]
    corr = sub.groupby(level="date").apply(lambda g: g.rank().corr()).groupby(level=1).mean()
    corr = corr.loc[X.columns, X.columns]
    pairs = [(a, b, corr.loc[a, b]) for i, a in enumerate(corr.index) for b in corr.columns[i + 1:]
             if abs(corr.loc[a, b]) >= thresh]
    pairs = pd.DataFrame(pairs, columns=["因子A", "因子B", "平均rank相關"]).sort_values(
        "平均rank相關", key=abs, ascending=False)
    return corr, pairs


def select_factors(X: pd.DataFrame, fwd: pd.Series, is_end, cfg: Config) -> tuple[list[str], pd.DataFrame]:
    """貪婪刪除高相關因子，只用樣本內（≤ is_end）數據。

    1. 依 IS |ICIR|（非重疊取樣）由高到低排序
    2. 依序檢查：與「已保留」因子的平均 rank 相關 |ρ| 全部 < 門檻才保留，否則刪除並記下被誰取代
    """
    from .model import daily_ic
    d = X.index.get_level_values("date")
    Xi, fi = X[d <= is_end], fwd[d <= is_end]
    corr, _ = factor_correlation(Xi)
    rows = {}
    for k in X.columns:
        ic = daily_ic(Xi[k], fi)
        nov = ic.iloc[::cfg.horizon]
        rows[k] = {"IS_IC": ic.mean(), "IS_ICIR": nov.mean() / nov.std()}
    tab = pd.DataFrame(rows).T
    tab["absICIR"] = tab["IS_ICIR"].abs()
    tab = tab.sort_values("absICIR", ascending=False)
    keep, note = [], {}
    for k in tab.index:
        clash = [(j, corr.loc[k, j]) for j in keep if abs(corr.loc[k, j]) >= cfg.corr_threshold]
        if clash:
            j, r = max(clash, key=lambda x: abs(x[1]))
            note[k] = f"刪除（與 {j} ρ={r:+.2f}）"
        else:
            keep.append(k)
            note[k] = "保留"
    tab["決定"] = pd.Series(note)
    return [k for k in X.columns if k in keep], tab.drop(columns="absICIR")
