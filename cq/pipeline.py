"""策略核心流程：因子 → Ridge walk-forward → 訊號 → 回測。供 backtest 與穩健性測試共用。"""
from __future__ import annotations

import logging

import pandas as pd

from .config import Config
from .factors import build_dataset, select_factors
from .model import walk_forward, daily_ic, select_alpha
from .portfolio import smooth_signal, build_targets
from .backtest import run_backtest

log = logging.getLogger(__name__)


def default_is_end(X: pd.DataFrame, cfg: Config) -> pd.Timestamp:
    dates = X.index.get_level_values("date").unique().sort_values()
    first_pred = dates[0] + pd.Timedelta(days=cfg.train_window + cfg.horizon + cfg.exec_lag)
    tradable = dates[dates >= first_pred]
    return tradable[int(len(tradable) * cfg.is_ratio)]


def run_strategy(cfg: Config, p: dict, uni: pd.DataFrame, alpha: float | None = None,
                 is_end: pd.Timestamp | None = None, dataset=None, factors: list[str] | None = None) -> dict:
    """
    alpha=None 時在 IS 內選 alpha；is_end=None 時依 cfg.is_ratio 決定。
    factors=None 且 cfg.drop_correlated 時，在 IS 內刪除高相關因子；給定 factors 則直接沿用。
    """
    X, y, fwd, raw = dataset if dataset is not None else build_dataset(p, uni, cfg)
    is_end = is_end if is_end is not None else default_is_end(X, cfg)
    factor_tab = None
    if factors is None and cfg.drop_correlated:
        factors, factor_tab = select_factors(X, fwd, is_end, cfg)
        dropped = [k for k in X.columns if k not in factors]
        log.info("factor selection (IS only): keep %d, drop %d: %s", len(factors), len(dropped), ", ".join(dropped))
    if factors is not None:
        X = X[factors]
        raw = {k: raw[k] for k in factors}
    alpha_tab = None
    if cfg.model_type != "ridge":
        alpha = alpha if alpha is not None else 0.0
    if alpha is None:
        log.info("selecting Ridge alpha on IS only ...")
        alpha, alpha_tab = select_alpha(X, y, fwd, cfg, is_end)
        log.info("chosen alpha = %g", alpha)
    pred, coefs = walk_forward(X, y, cfg, alpha)
    ic = daily_ic(pred, fwd)
    sig = smooth_signal(pred, cfg)
    targets = build_targets(sig, p, cfg, ic=ic)
    bt = run_backtest(targets, p, cfg)
    return dict(X=X, y=y, fwd=fwd, raw=raw, is_end=is_end, alpha=alpha, alpha_tab=alpha_tab,
                factors=list(X.columns), factor_tab=factor_tab,
                pred=pred, coefs=coefs, ic=ic, sig=sig, targets=targets, bt=bt)
