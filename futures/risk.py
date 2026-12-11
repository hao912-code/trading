"""複利回撤、15% 回撤預算槓桿，以及 H11 風險平價分散組合。

報酬約定：r 為「佔資金」的日報酬（引擎以初始資金、1 倍名目計）。複利版本假設部位跟著權益放大縮小，
也就是權益 = Π(1 + k·r)。槓桿 k 只用樣本內報酬決定（區塊 bootstrap 最差 5% 回撤 = 預算）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from cq.robustness import probabilistic_sharpe, expected_max_sharpe

BUDGET = 0.15
SHARED_FAMILIES = ("ma_cross", "donchian", "tsmom", "rsi_revert", "bollinger_revert", "turn_of_month")
PORT_MARKETS = ("TX→TMF", "NQ→MNQ", "BTC→BTCUSDT", "ETH→ETHUSDT")
MAX_LEVERAGE = 4.0


def comp_dd_series(r: pd.Series, k: float = 1.0) -> pd.Series:
    eq = (1 + k * r.fillna(0)).cumprod()
    return eq / eq.cummax() - 1


def comp_mdd(r: pd.Series, k: float = 1.0) -> float:
    return float(comp_dd_series(r, k).min()) if len(r) else np.nan


def cagr(r: pd.Series, k: float = 1.0) -> float:
    r = r.dropna()
    if len(r) < 20:
        return np.nan
    eq = float((1 + k * r).prod())
    yrs = (r.index.max() - r.index.min()).days / 365.25
    return eq ** (1 / max(yrs, 1e-9)) - 1 if eq > 0 else -1.0


def _boot_paths(r: pd.Series, n: int = 1000, block: int = 20, seed: int = 1) -> np.ndarray:
    x = r.dropna().values
    T = len(x)
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(T / block))
    idx = (rng.integers(0, T - block + 1, (n, nb))[:, :, None] + np.arange(block)).reshape(n, -1)[:, :T]
    return x[idx]


def _boot_worst(paths: np.ndarray, k: float, q: float = 0.05) -> float:
    eq = np.cumprod(1 + k * paths, axis=1)
    mdd = (eq / np.maximum.accumulate(eq, axis=1) - 1).min(1)
    return float(np.quantile(mdd, q))


def budget_leverage(r_is: pd.Series, budget: float = BUDGET, cap: float = MAX_LEVERAGE) -> float:
    """只用樣本內報酬：bootstrap 最差 5% 複利回撤剛好 = 預算的槓桿（二分法）。"""
    r_is = r_is.dropna()
    if len(r_is) < 60 or r_is.std() == 0:
        return np.nan
    P = _boot_paths(r_is)
    if _boot_worst(P, cap) > -budget:
        return cap
    lo, hi = 0.0, cap
    for _ in range(40):
        k = (lo + hi) / 2
        lo, hi = (k, hi) if _boot_worst(P, k) > -budget else (lo, k)
    return lo


def risk_report(r: pd.Series, split: str, budget: float = BUDGET) -> dict:
    """單一策略的風險摘要（給報表）：1 倍與回撤預算槓桿下的複利回撤、年化。"""
    sp = pd.Timestamp(split)
    r_is, r_oos = r[r.index < sp], r[r.index >= sp]
    k = budget_leverage(r_is, budget)
    out = {"budget": budget, "mdd_1x": comp_mdd(r), "cagr_1x": cagr(r),
           "k": k, "mdd_k": comp_mdd(r, k) if np.isfinite(k) else None,
           "mdd_k_is": comp_mdd(r_is, k) if np.isfinite(k) else None,
           "mdd_k_oos": comp_mdd(r_oos, k) if np.isfinite(k) else None,
           "cagr_k": cagr(r, k) if np.isfinite(k) else None,
           "cagr_k_is": cagr(r_is, k) if np.isfinite(k) else None,
           "cagr_k_oos": cagr(r_oos, k) if np.isfinite(k) else None}
    out["oos_within_budget"] = out["mdd_k_oos"] is not None and out["mdd_k_oos"] >= -budget
    return out


def _sr(r: pd.Series) -> float:
    r = r.dropna()
    if len(r) < 20 or r.std() == 0:
        return np.nan
    yrs = (r.index.max() - r.index.min()).days / 365.25
    return float(r.mean() / r.std() * np.sqrt(len(r) / max(yrs, 1e-9)))


def risk_parity(rets: pd.DataFrame, lookback: int = 60) -> pd.DataFrame:
    """每月第一天用過去 lookback 個交易日（各成分自己的交易日）的波動，權重 ∝ 1/波動；只用前一天以前的資料。"""
    vol = pd.DataFrame({c: rets[c][rets[c] != 0].rolling(lookback, min_periods=lookback // 2).std()
                        .reindex(rets.index).ffill() for c in rets})
    vol = vol.shift(1)
    per = rets.index.to_series().dt.to_period("M")
    first = per.ne(per.shift(1))
    w = (1 / vol).where(first, axis=0)
    w = w.div(w.sum(axis=1), axis=0).ffill().fillna(0)
    return w


def build_portfolio(allg: pd.DataFrame, split: str, n_trials: int, var_sr_daily: float, cost2_fn=None) -> dict:
    """H11：每個市場取共用家族中樣本內 Sharpe 最高的一組 → 風險平價 → 樣本內決定的回撤預算槓桿。"""
    comps, rets, rets2 = [], {}, {}
    for u in PORT_MARKETS:
        g = allg[(allg["universe"] == u) & allg["family"].isin(SHARED_FAMILIES) & (allg["is_trades"] >= 30)]
        if not len(g) or g["is_sharpe"].isna().all():
            continue
        b = g.loc[g["is_sharpe"].idxmax()]
        comps.append({"universe": u, "family": b["family"], "params": b["params"], "is_sharpe": float(b["is_sharpe"])})
        r = b["ret"].copy()
        r.index = pd.to_datetime(r.index)
        rets[u] = r
        if cost2_fn is not None:
            r2 = cost2_fn(b)
            r2.index = pd.to_datetime(r2.index)
            rets2[u] = r2
    R = pd.DataFrame(rets).sort_index().fillna(0)
    sp = pd.Timestamp(split)
    R = R[R.index >= R.apply(lambda c: c.ne(0).idxmax()).max()]           # 從四個成分都開始交易後才算
    w = risk_parity(R)
    port = (w * R).sum(axis=1)
    k = budget_leverage(port[port.index < sp])
    pr = port * k
    r_is, r_oos = pr[pr.index < sp], pr[pr.index >= sp]
    sr_is, sr_oos, sr_all = _sr(r_is), _sr(r_oos), _sr(pr)
    checks = []
    chk = lambda name, ok, value, rule: checks.append({"name": name, "passed": bool(ok), "value": value, "rule": rule, "detail": ""})
    chk("1 樣本外表現", sr_oos > 0 and sr_oos >= 0.5 * sr_is, f"IS {sr_is:.2f} → OOS {sr_oos:.2f}", "OOS Sharpe > 0 且 ≥ IS × 0.5")
    chk("2 Walk-forward 重新最佳化", True, "不適用（組合沒有網格）", "成分已各自驗證")
    chk("3 參數高原", True, "不適用（組合沒有參數網格）", "成分已各自驗證")
    if rets2:
        R2 = pd.DataFrame(rets2).sort_index().fillna(0).reindex(R.index).fillna(0)
        p2 = (w * R2).sum(axis=1) * k
        s2a, s2o = _sr(p2), _sr(p2[p2.index >= sp])
        chk("4 成本壓力（×2）", s2a > 0 and s2o > 0, f"全期 {s2a:.2f}／OOS {s2o:.2f}", "成本加倍後全期與 OOS Sharpe 都 > 0")
    yr = pr.groupby(pr.index.year).agg(["sum", "count"])
    yr = yr[yr["count"] >= 30]["sum"]
    top = yr.max() / yr[yr > 0].sum() if (yr > 0).any() else 1.0
    chk("5 子期間穩定", (yr > 0).mean() >= 0.6 and top <= 0.5, f"{(yr > 0).sum()}/{len(yr)} 年賺錢；最佳年佔 {top:.0%}", "≥ 60% 年份賺錢且單年 ≤ 總獲利 50%")
    chk("6 隨機對照", True, "不適用（成分已各自做過）", "成分已各自驗證")
    ppy = len(pr) / max((pr.index.max() - pr.index.min()).days / 365.25, 1e-9)
    sr0 = expected_max_sharpe(var_sr_daily, n_trials)
    dsr = probabilistic_sharpe(pr, sr0)
    chk("7 多重檢定（Deflated Sharpe）", dsr > 0.95, f"DSR {dsr:.3f}（N={n_trials}，運氣門檻年化 Sharpe {sr0 * np.sqrt(ppy):.2f}）", "DSR > 0.95")
    mdd_oos = comp_mdd(r_oos)
    chk("8 回撤預算", mdd_oos >= -BUDGET, f"樣本外複利最大回撤 {mdd_oos:.1%}（槓桿 {k:.2f} 倍，只用樣本內決定）", f"樣本外最大回撤 ≤ {BUDGET:.0%}")
    eq = (1 + pr).cumprod()
    dd = eq / eq.cummax() - 1
    comp_alone = {u: {"sharpe": _sr(R[u][R[u] != 0]), "mdd_1x": comp_mdd(R[u])} for u in R}
    return {
        "components": comps, "k": k, "split": split, "checks": checks, "passed": sum(c["passed"] for c in checks),
        "metrics": {"IS": {"Sharpe": sr_is, "年化": cagr(r_is), "最大回撤": comp_mdd(r_is)},
                    "OOS": {"Sharpe": sr_oos, "年化": cagr(r_oos), "最大回撤": mdd_oos},
                    "全期": {"Sharpe": sr_all, "年化": cagr(pr), "最大回撤": comp_mdd(pr), "年化波動": float(pr.std() * np.sqrt(ppy))}},
        "corr": {"names": list(R.columns), "m": R[(R != 0).all(axis=1)].corr().round(3).values.tolist()},
        "weights_avg": {u: float(w[u].mean()) for u in w}, "weights_latest": {u: float(w[u].iloc[-1]) for u in w},
        "components_alone": comp_alone,
        "equity": {"t": [d.strftime("%Y-%m-%d") for d in eq.index], "eq": [round(float(x), 5) for x in eq.values],
                   "dd": [round(float(x), 5) for x in dd.values]},
        "yearly": {str(y): float((1 + g).prod() - 1) for y, g in pr.groupby(pr.index.year)},
        "notes": "權重每月調整一次的額外交易成本未計；台幣與美元報酬各以初始資金百分比計，未做匯率換算。",
    }
