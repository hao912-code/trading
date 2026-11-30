"""機器學習層：Ridge 回歸合成因子，walk-forward 滾動訓練 + purge 防止標籤洩漏。"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from .config import Config

log = logging.getLogger(__name__)


def fit_coefs(Xtr: np.ndarray, ytr: np.ndarray, model_type: str, alpha: float) -> tuple[np.ndarray, float]:
    """回傳 (係數, 截距)。
      ridge    : Ridge 回歸
      ew_sign  : 每個因子權重相同（1/K），方向 = 訓練窗內與標籤的相關係數正負號
      ew_prior : 每個因子權重相同（1/K），方向全取 +1（factors.py 已依經濟直覺調好正負號）
    """
    k = Xtr.shape[1]
    if model_type == "ridge":
        m = Ridge(alpha=alpha, fit_intercept=True).fit(Xtr, ytr)
        return m.coef_, float(m.intercept_)
    if model_type == "ew_sign":
        yc = ytr - ytr.mean()
        return np.sign(Xtr.T @ yc) / k, 0.0
    if model_type == "ew_prior":
        return np.ones(k) / k, 0.0
    raise ValueError(model_type)


def walk_forward(X: pd.DataFrame, y: pd.Series, cfg: Config, alpha: float,
                 pred_start=None, pred_end=None, model_type: str | None = None):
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
        coef, b0 = fit_coefs(X[tr].values, y[tr].values, model_type or cfg.model_type, alpha)
        coefs[d] = pd.Series(coef, index=X.columns)
        te = (d_idx >= d) & (d_idx <= d_next)
        preds.append(pd.Series(X[te].values @ coef + b0, index=X.index[te]))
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
        pred, _ = walk_forward(X, y, cfg, a, pred_end=is_end, model_type="ridge")
        ic = daily_ic(pred, fwd)
        # 非重疊取樣計算 IC_IR，避免重疊標籤高估 t 值
        ic_nov = ic.iloc[::cfg.horizon]
        rows.append(dict(alpha=a, ic_mean=ic.mean(), icir=ic_nov.mean() / ic_nov.std(), n=len(ic)))
        log.info("  alpha=%-8g IS IC=%.4f  ICIR=%.3f", a, rows[-1]["ic_mean"], rows[-1]["icir"])
    tab = pd.DataFrame(rows).set_index("alpha")
    best = float(tab["icir"].idxmax())
    return best, tab
