"""七大過度擬合驗證。每一項回傳 {name, passed, value, rule, detail}。

  1 樣本外表現        固定參數：OOS Sharpe > 0 且 ≥ IS Sharpe × 0.5
  2 Walk-forward      每年只用過去數據在同一網格重選參數、交易下一年；串起來的 Sharpe > 0
  3 參數高原          相鄰參數（只差一個參數一格）的 IS Sharpe 中位數 ≥ 選中者 × 0.5
  4 成本壓力          成本 ×2 後，全期與 OOS Sharpe 都 > 0
  5 子期間穩定        ≥ 60% 年份賺錢，且單一年份獲利 ≤ 總獲利 50%
  6 隨機對照          部位序列隨機循環平移 500 次（保留持倉比例與交易次數），實際 Sharpe 勝過 95%
  7 多重檢定          以累計試驗次數 N 計算的 Deflated Sharpe（全期）> 0.95
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from cq.robustness import probabilistic_sharpe, expected_max_sharpe
from . import engine


def _sr(r: pd.Series) -> float:
    r = r.dropna()
    if len(r) < 20 or r.std() == 0:
        return np.nan
    yrs = (r.index.max() - r.index.min()).days / 365.25
    return r.mean() / r.std() * np.sqrt(len(r) / max(yrs, 1e-9))


def _chk(name, passed, value, rule, detail=""):
    return {"name": name, "passed": bool(passed), "value": value, "rule": rule, "detail": detail}


def bootstrap(r: pd.Series, ppy: float, block: int = 20, n: int = 2000, seed: int = 1) -> dict:
    """區塊 bootstrap（保留波動叢聚）；依實際每年交易日數 ppy 年化，報酬以初始資金計（不複利）。"""
    x = r.dropna().values
    T = len(x)
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(T / block))
    idx = (rng.integers(0, T - block + 1, (n, nb))[:, :, None] + np.arange(block)).reshape(n, -1)[:, :T]
    s = x[idx]
    sr = s.mean(1) / s.std(1, ddof=1) * np.sqrt(ppy)
    ann = s.mean(1) * ppy
    cum = np.cumsum(s, axis=1)
    mdd = (cum - np.maximum.accumulate(cum, axis=1)).min(1)
    q = lambda a, p: float(np.quantile(a, p))
    return {"Sharpe 2.5%": q(sr, .025), "Sharpe 中位": q(sr, .5), "Sharpe 97.5%": q(sr, .975), "P(Sharpe≤0)": float((sr <= 0).mean()),
            "年化報酬 2.5%": q(ann, .025), "年化報酬 97.5%": q(ann, .975), "最大回撤 中位": q(mdd, .5), "最大回撤 5%（最差）": q(mdd, .05)}


def neighbors(params: dict, grid: list[dict]) -> list[dict]:
    """網格中只差一個參數、且差「一格」的組合。"""
    keys = list(params)
    vals = {k: sorted({g[k] for g in grid}, key=lambda v: (str(type(v)), v)) for k in keys}
    out = []
    for g in grid:
        diff = [k for k in keys if g[k] != params[k]]
        if len(diff) != 1:
            continue
        k = diff[0]
        if isinstance(params[k], (int, float)) and not isinstance(params[k], bool):
            i, j = vals[k].index(params[k]), vals[k].index(g[k])
            if abs(i - j) != 1:
                continue
        out.append(g)
    return out


def walk_forward(grid_returns: dict[str, pd.Series], grid_trades: dict[str, int], train_years: int = 5,
                 min_train_years: int = 2) -> pd.Series:
    """grid_returns：每組參數在全期的日報酬（部位是因果的，所以先算全期再切片不會偷看）。"""
    any_r = next(iter(grid_returns.values()))
    years = sorted(any_r.index.year.unique())
    first = any_r.index.min()
    out = []
    for y in years:
        tr_start = max(pd.Timestamp(f"{y - train_years}-01-01"), first)
        if (pd.Timestamp(f"{y}-01-01") - tr_start).days < 365 * min_train_years:
            continue
        best, best_sr = None, -np.inf
        for key, r in grid_returns.items():
            tr = r[(r.index >= tr_start) & (r.index < pd.Timestamp(f"{y}-01-01"))]
            s = _sr(tr)
            if np.isfinite(s) and s > best_sr and (tr != 0).sum() >= 20:
                best, best_sr = key, s
        if best is not None:
            r = grid_returns[best]
            out.append(r[r.index.year == y])
    return pd.concat(out) if out else pd.Series(dtype=float)


def run_checks(ctx: dict) -> list[dict]:
    """ctx：bars, pos（選中參數的口數序列）, spec, capital, split, params, grid, grid_is_sr,
    grid_returns, grid_trades, n_trials, var_sr_daily。"""
    bars, pos, spec, cap, split = ctx["bars"], ctx["pos"], ctx["spec"], ctx["capital"], pd.Timestamp(ctx["split"])
    res = engine.run(bars, pos, spec, cap, with_trades=False)
    r = res["daily"]["ret"]
    r_is, r_oos = r[r.index < split], r[r.index >= split]
    sr_is, sr_oos, sr_all = _sr(r_is), _sr(r_oos), _sr(r)
    checks = []

    checks.append(_chk("1 樣本外表現", sr_oos > 0 and sr_oos >= 0.5 * sr_is,
                       f"IS {sr_is:.2f} → OOS {sr_oos:.2f}", "OOS Sharpe > 0 且 ≥ IS × 0.5"))

    wf = walk_forward(ctx["grid_returns"], ctx["grid_trades"])
    wf_sr = _sr(wf)
    checks.append(_chk("2 Walk-forward 重新最佳化", wf_sr > 0, f"{wf_sr:.2f}（{wf.index.year.min() if len(wf) else '-'}–{wf.index.year.max() if len(wf) else '-'}）",
                       "每年用過去 5 年重選參數，串起來 Sharpe > 0"))

    nb = neighbors(ctx["params"], ctx["grid"])
    nb_sr = [ctx["grid_is_sr"][str(sorted(g.items()))] for g in nb]
    med = float(np.nanmedian(nb_sr)) if nb_sr else np.nan
    checks.append(_chk("3 參數高原", bool(nb_sr) and med >= 0.5 * sr_is,
                       f"相鄰 {len(nb_sr)} 組中位 {med:.2f} vs 選中 {sr_is:.2f}", "相鄰參數 IS Sharpe 中位數 ≥ 選中 × 0.5"))

    r2 = engine.run(bars, pos, spec, cap, with_trades=False, cost_mult=2.0)["daily"]["ret"]
    s2_all, s2_oos = _sr(r2), _sr(r2[r2.index >= split])
    checks.append(_chk("4 成本壓力（×2）", s2_all > 0 and s2_oos > 0, f"全期 {s2_all:.2f}／OOS {s2_oos:.2f}",
                       "成本加倍後全期與 OOS Sharpe 都 > 0"))

    yr = r.groupby(r.index.year).agg(["sum", "count"])
    yr = yr[yr["count"] >= 30]["sum"]
    pos_share = (yr > 0).mean() if len(yr) else 0
    top_share = yr.max() / yr[yr > 0].sum() if (yr > 0).any() else 1.0
    checks.append(_chk("5 子期間穩定", pos_share >= 0.6 and top_share <= 0.5,
                       f"{(yr > 0).sum()}/{len(yr)} 年賺錢；最佳年佔 {top_share:.0%}", "≥ 60% 年份賺錢且單年 ≤ 總獲利 50%"))

    rng = np.random.default_rng(ctx.get("seed", 0))
    n = len(pos)
    null = []
    for _ in range(ctx.get("n_perm", 500)):
        k = int(rng.integers(20, n - 20))
        pp = pd.Series(np.roll(pos.values, k), index=pos.index)
        null.append(_sr(engine.run(bars, pp, spec, cap, with_trades=False)["daily"]["ret"]))
    null = np.array(null)
    pval = float((np.sum(null >= sr_all) + 1) / (len(null) + 1))
    checks.append(_chk("6 隨機對照", pval < 0.05, f"p = {pval:.3f}（隨機中位 {np.nanmedian(null):.2f}）",
                       "部位隨機平移 500 次，實際 Sharpe 勝過 95%"))

    ppy = len(r) / max((r.index.max() - r.index.min()).days / 365.25, 1e-9)       # 每年交易日數
    sr0 = expected_max_sharpe(ctx["var_sr_daily"], ctx["n_trials"])
    dsr = probabilistic_sharpe(r, sr0)
    checks.append(_chk("7 多重檢定（Deflated Sharpe）", dsr > 0.95,
                       f"DSR {dsr:.3f}（N={ctx['n_trials']}，運氣門檻年化 Sharpe {sr0 * np.sqrt(ppy):.2f}）", "DSR > 0.95"))

    boot = bootstrap(r, ppy)
    return checks, {"walk_forward": wf, "null_sharpes": null, "bootstrap": boot, "yearly": yr,
                    "sr_is": sr_is, "sr_oos": sr_oos, "sr_all": sr_all}
