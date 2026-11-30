"""機器學習層：Ridge 回歸合成因子，walk-forward 滾動訓練 + purge 防止標籤洩漏。"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from .config import Config

log = logging.getLogger(__name__)


def walk_forward(X: pd.DataFrame, y: pd.Series, cfg: Config, alpha: float,
                 pred_start=None, pred_end=None):
    """
    每 retrain_every 天在日期 d 重新訓練：
      訓練樣本日期 t 需滿足 t <= d - (horizon + exec_lag)  ← purge：標籤在 d 當下必須已實現
      且 t > d - purge - train_window
    用該模型預測 [d, 下一次訓練日) 的樣本。
    """
    dates = X.index.get_level_values("date").unique().sort_values()
    purge = pd.Timedelta(days=cfg.horizon + cfg.exec_lag)
    win = pd.Timedelta(days=cfg.train_window)
    first = dates[0] + win + purge
    pred_dates = dates[dates >= max(first, pd.Timestamp(pred_start) if pred_start else first)]
    if pred_end is not None:
        pred_dates = pred_dates[pred_dates <= pd.Timestamp(pred_end)]

    d_idx = X.index.get_level_values("date")
    valid = y.notna()
    preds, coefs = [], {}
    for i in range(0, len(pred_dates), cfg.retrain_every):
        d = pred_dates[i]
        d_next = pred_dates[min(i + cfg.retrain_every, len(pred_dates)) - 1]
        tr = valid & (d_idx <= d - purge) & (d_idx > d - purge - win)
        if tr.sum() < 500:
            continue
        m = Ridge(alpha=alpha, fit_intercept=True).fit(X[tr].values, y[tr].values)
        coefs[d] = pd.Series(m.coef_, index=X.columns)
        te = (d_idx >= d) & (d_idx <= d_next)
        preds.append(pd.Series(m.predict(X[te].values), index=X.index[te]))
    pred = pd.concat(preds).sort_index() if preds else pd.Series(dtype=float)
    return pred, pd.DataFrame(coefs).T


def daily_ic(pred: pd.Series, target: pd.Series) -> pd.Series:
    """每日 Spearman rank IC。"""
    df = pd.concat({"p": pred, "y": target}, axis=1).dropna()
    return df.groupby(level="date").apply(
        lambda g: g["p"].rank().corr(g["y"].rank()) if len(g) >= 5 else np.nan).dropna()


def select_alpha(X, y, fwd, cfg: Config, is_end) -> tuple[float, pd.DataFrame]:
    """只在樣本內 (IS) 做超參數選擇：比較各 alpha 的 walk-forward rank IC。"""
    rows = []
    for a in cfg.alphas:
        pred, _ = walk_forward(X, y, cfg, a, pred_end=is_end)
        ic = daily_ic(pred, fwd)
        # 非重疊取樣計算 IC_IR，避免重疊標籤高估 t 值
        ic_nov = ic.iloc[::cfg.horizon]
        rows.append(dict(alpha=a, ic_mean=ic.mean(), icir=ic_nov.mean() / ic_nov.std(), n=len(ic)))
        log.info("  alpha=%-8g IS IC=%.4f  ICIR=%.3f", a, rows[-1]["ic_mean"], rows[-1]["icir"])
    tab = pd.DataFrame(rows).set_index("alpha")
    best = float(tab["icir"].idxmax())
    return best, tab
