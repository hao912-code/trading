"""回測引擎：權重漂移、手續費 + 價差 + 衝擊成本、永續資金費率。"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import Config


def run_backtest(targets: pd.DataFrame, p: dict, cfg: Config) -> pd.DataFrame:
    """
    時序（避免前視偏差）：
      - targets 的 index = 訊號日 s（用 s 日收盤資訊）
      - 於 s + exec_lag 日收盤成交（以收盤價成交，並付成本）
      - 之後每天 PnL = Σ w_i * r_i，權重隨價格漂移
    所有部位視為 USDT 永續合約：持有者支付 w_i * funding_i（多頭付、空頭收）。
    """
    close = p["close"]
    r = close.pct_change(fill_method=None)
    fund = p["funding"]
    adv = p["quote_volume"].rolling(20, min_periods=5).mean().shift(1)   # 用前一日 ADV 估衝擊

    dates = close.index
    pos = {dates.get_loc(d): d for d in targets.index if d in dates}
    exec_map = {}
    for i, d in pos.items():
        j = i + cfg.exec_lag
        if j < len(dates):
            exec_map[dates[j]] = targets.loc[d]

    start = min(exec_map) if exec_map else dates[0]
    cols = close.columns
    tidx = np.where(dates >= start)[0]
    # 轉成 numpy 陣列加速（語意與逐日 pandas 版本相同）
    R = r.reindex(columns=cols).values
    F = fund.reindex(columns=cols).fillna(0.0).values
    A = adv.reindex(columns=cols).fillna(1e6).clip(lower=1e5).values
    C_nan = close.isna().values
    TG = {dates.get_loc(t): v.reindex(cols).fillna(0.0).values for t, v in exec_map.items()}
    lin = (cfg.fee_bps + cfg.half_spread_bps) / 1e4

    w = np.zeros(len(cols))
    nav, recs = 1.0, []
    hedge_j = cols.get_loc(cfg.hedge_symbol) if cfg.beta_hedge != "none" and cfg.hedge_symbol in cols else None
    for k in tidx:
        rt = R[k]
        dead = np.isnan(rt) & (w != 0)        # 下架 / 無報價：以最後價格強制平倉，另扣出場滑價
        rt = np.nan_to_num(rt)
        L, S = w > 0, w < 0                    # 多空腿歸因（以漂移前權重判定）
        j = hedge_j if hedge_j is not None else cols.get_loc("BTCUSDT") if "BTCUSDT" in cols else None
        btc_w, btc_g = (float(w[j]), float(w[j] * rt[j])) if j is not None else (0.0, 0.0)
        gross = float(w @ rt)
        g_l, g_s = float(w[L] @ rt[L]), float(w[S] @ rt[S])
        fcost = float(w @ F[k])
        f_l, f_s = float(w[L] @ F[k][L]), float(w[S] @ F[k][S])
        w = w * (1 + rt) / (1 + gross)

        is_rebal = k in TG
        tgt = TG[k].copy() if is_rebal else (w.copy() if dead.any() else None)
        cost = turnover = c_l = c_s = 0.0
        if tgt is not None:
            tgt[dead | C_nan[k]] = 0.0
            if is_rebal:
                # 部分調倉 + 不交易帶；新開/平倉（目標或現有為 0）則一次到位
                full = (tgt == 0) | (w == 0)
                rate = np.full(len(w), 1.0 if cfg.portfolio_method == "optimizer" else cfg.trade_rate)  # 最佳化器已內含成本取捨
                if hedge_j is not None:
                    rate[hedge_j] = 1.0                      # 對沖部位一次到位，不分批
                step = (tgt - w) * np.where(full, 1.0, rate)
                step[(np.abs(step) < cfg.min_trade) & (tgt != 0)] = 0.0
                tgt = w + step
                tgt[np.abs(tgt) < 1e-6] = 0.0
            trade = np.abs(tgt - w)
            impact = cfg.impact_coef * np.sqrt(trade * cfg.capital * nav / A[k])
            cvec = trade * (lin + impact) + cfg.delist_exit_cost * np.abs(w) * dead
            cost = float(cvec.sum())
            long_side = (w > 0) | ((w == 0) & (tgt > 0))          # 成本歸到交易前（或新開倉）所屬的那一腿
            c_l, c_s = float(cvec[long_side].sum()), float(cvec[~long_side].sum())
            turnover = float(trade.sum())
            w = tgt
        net = gross - fcost - cost
        nav *= 1 + net
        recs.append((dates[k], gross, -fcost, -cost, net, nav, turnover,
                     float(w[w > 0].sum()), float(-w[w < 0].sum()), int((w != 0).sum()), int(dead.sum()),
                     g_l, g_s, -f_l, -f_s, -c_l, -c_s, btc_w, btc_g))
    return pd.DataFrame(recs, columns=["date", "gross_ret", "funding", "cost", "net_ret", "nav", "turnover",
                                       "long_exp", "short_exp", "n_pos", "n_delisted",
                                       "long_gross", "short_gross", "long_funding", "short_funding",
                                       "long_cost", "short_cost", "btc_w", "btc_gross"]).set_index("date")
