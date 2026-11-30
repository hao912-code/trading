"""穩健性檢驗：
  1. 參數敏感度掃描（一次只動一個參數，只看樣本內，避免用 OOS 選參數）
  2. 因子 / 訊號穩定性：逐年 IC、市況分組、Ridge 係數符號一致性、因子相關性、IC 衰減
  3. 統計可信度：block bootstrap 信賴區間、Deflated Sharpe Ratio、Newey-West alpha t 值
"""
from __future__ import annotations

import logging
import os
from dataclasses import replace

import numpy as np
import pandas as pd
from scipy import stats

from .config import Config
from .data import load_data
from .factors import forward_return
from .model import daily_ic
from .pipeline import run_strategy
from .portfolio import smooth_signal, build_targets
from .backtest import run_backtest
from . import evaluation as ev

log = logging.getLogger(__name__)
ANN = 365

# 模型參數改變需重新訓練；組合參數只需重建權重 + 回測
MODEL_PARAMS = {"horizon", "train_window", "retrain_every"}
SWEEP = {
    "horizon": [1, 3, 5, 10],
    "train_window": [180, 365, 730],
    "long_quantile": [0.10, 0.20, 0.30],
    "short_quantile": [0.05, 0.10, 0.20],
    "rebalance_every": [1, 3, 5, 7],
}


# =====================================================================
# 1. 參數敏感度
# =====================================================================
def _sharpe(r: pd.Series) -> float:
    r = r.dropna()
    return r.mean() / r.std() * np.sqrt(ANN) if len(r) > 5 and r.std() > 0 else np.nan


def parameter_sweep(cfg: Config, p, uni, base: dict, sweep: dict = SWEEP) -> pd.DataFrame:
    is_end, alpha = base["is_end"], base["alpha"]
    rows = []
    for param, values in sweep.items():
        for v in values:
            is_base = getattr(cfg, param) == v
            if is_base:
                bt, ic = base["bt"], base["ic"]
            else:
                c2 = replace(cfg, **{param: v})
                if param in MODEL_PARAMS:
                    res = run_strategy(c2, p, uni, alpha=alpha, is_end=is_end)
                    bt, ic = res["bt"], res["ic"]
                else:
                    targets = build_targets(smooth_signal(base["pred"], c2), p, c2)
                    bt, ic = run_backtest(targets, p, c2), base["ic"]
            m = bt.index <= is_end
            b = bt[m]
            yrs = m.sum() / ANN
            rows.append(dict(param=param, value=v, base=is_base,
                             IS_Sharpe=_sharpe(b["net_ret"]), IS_gross_Sharpe=_sharpe(b["gross_ret"]),
                             IS_CAGR=(1 + b["net_ret"]).prod() ** (1 / yrs) - 1,
                             IS_MaxDD=((1 + b["net_ret"]).cumprod() / (1 + b["net_ret"]).cumprod().cummax() - 1).min(),
                             IS_turnover=b["turnover"].sum() / yrs / 2,
                             IS_IC=ic[ic.index <= is_end].mean(),
                             daily_sr=b["net_ret"].mean() / b["net_ret"].std()))
            log.info("  sweep %-16s = %-6s IS Sharpe %.2f", param, v, rows[-1]["IS_Sharpe"])
    return pd.DataFrame(rows)


def plateau_check(sw: pd.DataFrame) -> pd.DataFrame:
    """每個參數：基準值是否落在高原上。尖峰 = 基準是最高，且最差鄰居不到基準的一半。"""
    out = {}
    for param, g in sw.groupby("param", sort=False):
        b = g.loc[g["base"], "IS_Sharpe"].iloc[0]
        others = g.loc[~g["base"], "IS_Sharpe"]
        spike = b >= g["IS_Sharpe"].max() and others.min() < 0.5 * b
        out[param] = {"基準 Sharpe": b, "最低": g["IS_Sharpe"].min(), "最高": g["IS_Sharpe"].max(),
                      "全部>0": bool((g["IS_Sharpe"] > 0).all()),
                      "判定": "⚠ 尖峰" if spike else ("⚠ 有負值" if (g["IS_Sharpe"] <= 0).any() else "✓ 高原")}
    return pd.DataFrame(out).T


# =====================================================================
# 2. 穩定性
# =====================================================================
def yearly_table(ic: pd.Series, bt: pd.DataFrame, is_end, horizon: int) -> pd.DataFrame:
    rows = {}
    for y, g in ic.groupby(ic.index.year):
        nov = g.iloc[::horizon]
        b = bt.loc[bt.index.year == y]
        rows[y] = {"樣本": "OOS" if g.index[0] > is_end else ("IS/OOS" if g.index[-1] > is_end else "IS"),
                   "IC均值": g.mean(), "ICIR": nov.mean() / nov.std(), "IC>0比例": (g > 0).mean(),
                   "淨Sharpe": _sharpe(b["net_ret"]), "毛Sharpe": _sharpe(b["gross_ret"]),
                   "淨報酬": (1 + b["net_ret"]).prod() - 1}
    return pd.DataFrame(rows).T


def regime_table(p, uni, ic: pd.Series, bt: pd.DataFrame) -> pd.DataFrame:
    """市況全部用當時已知資訊判定（ex ante），避免事後分組。"""
    close = p["close"]
    btc = next((c for c in close.columns if c.startswith("BTC")), close.columns[0])
    trend = np.where(close[btc] > close[btc].rolling(200, min_periods=100).mean(), "BTC>MA200(多頭)", "BTC<MA200(空頭)")
    trend = pd.Series(trend, index=close.index).where(close[btc].rolling(200, min_periods=100).mean().notna())
    mret = close.pct_change(fill_method=None).where(uni.shift(1, fill_value=False)).mean(axis=1)
    v30 = mret.rolling(30).std()
    vmed = v30.rolling(365, min_periods=120).median()
    volr = pd.Series(np.where(v30 > vmed, "高波動", "低波動"), index=close.index).where(vmed.notna())
    rows = {}
    for name, lab in [("趨勢", trend), ("波動", volr)]:
        for k in lab.dropna().unique():
            d = lab.index[lab == k]
            b = bt.loc[bt.index.intersection(d)]
            i = ic.loc[ic.index.intersection(d)]
            rows[(name, k)] = {"天數": len(b), "IC均值": i.mean(), "IC>0比例": (i > 0).mean(),
                               "淨Sharpe": _sharpe(b["net_ret"]), "毛Sharpe": _sharpe(b["gross_ret"]),
                               "年化淨報酬": b["net_ret"].mean() * ANN}
    return pd.DataFrame(rows).T


def factor_yearly_ic(raw: dict, fwd_wide: pd.DataFrame) -> pd.DataFrame:
    fr = fwd_wide.rank(axis=1)
    out = {}
    for k, f in raw.items():
        ic = f.rank(axis=1).corrwith(fr, axis=1).dropna()
        out[k] = ic.groupby(ic.index.year).mean()
    return pd.DataFrame(out).T


def factor_sign_consistency(fy: pd.DataFrame, is_years: list[int]) -> pd.Series:
    """各因子：IS 平均 IC 的方向，在所有年份中維持同號的比例。"""
    sgn = np.sign(fy[[y for y in fy.columns if y in is_years]].mean(axis=1))
    return (np.sign(fy).eq(sgn, axis=0)).mean(axis=1)


def coef_stability(coefs: pd.DataFrame) -> pd.DataFrame:
    sg = np.sign(coefs)
    pos = (sg > 0).mean()
    t = pd.DataFrame({"平均係數": coefs.mean(), "係數std": coefs.std(),
                      "為正比例": pos, "符號翻轉次數": (sg.diff().abs() > 0).sum(),
                      "一致性": np.maximum(pos, 1 - pos)})
    t["判定"] = np.where(t["一致性"] >= 0.7, "✓ 穩定", "⚠ 不穩")
    return t.sort_values("一致性", ascending=False)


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


def ic_decay(pred: pd.Series, p, uni, cfg: Config, is_end, horizons=(1, 3, 5, 10, 20)) -> pd.DataFrame:
    rows = {}
    for h in horizons:
        f = forward_return(p["close"], h, cfg.exec_lag, cfg.delist_exit_cost).where(uni).stack(future_stack=True)
        f.index.names = ["date", "symbol"]
        ic = daily_ic(pred, f)
        rows[f"{h}日"] = {"IS_IC": ic[ic.index <= is_end].mean(), "OOS_IC": ic[ic.index > is_end].mean(),
                          "IS_IC/√h": ic[ic.index <= is_end].mean() / np.sqrt(h)}
    return pd.DataFrame(rows).T


# =====================================================================
# 3. 統計可信度
# =====================================================================
def block_bootstrap(ret: pd.Series, block: int = 20, n: int = 5000, seed: int = 0) -> pd.DataFrame:
    """Moving block bootstrap（保留波動叢聚與自相關）。"""
    x = ret.dropna().values
    T = len(x)
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(T / block))
    starts = rng.integers(0, T - block + 1, size=(n, nb))
    idx = (starts[:, :, None] + np.arange(block)).reshape(n, -1)[:, :T]
    s = x[idx]
    nav = np.cumprod(1 + s, axis=1)
    return pd.DataFrame({
        "Sharpe": s.mean(1) / s.std(1, ddof=1) * np.sqrt(ANN),
        "CAGR": nav[:, -1] ** (ANN / T) - 1,
        "MaxDD": (nav / np.maximum.accumulate(nav, axis=1) - 1).min(1),
    })


def bootstrap_summary(bs: pd.DataFrame) -> dict:
    q = bs.quantile([0.025, 0.5, 0.975])
    return {"Sharpe 2.5%": q.loc[0.025, "Sharpe"], "Sharpe 中位": q.loc[0.5, "Sharpe"],
            "Sharpe 97.5%": q.loc[0.975, "Sharpe"], "P(Sharpe≤0)": (bs["Sharpe"] <= 0).mean(),
            "CAGR 2.5%": q.loc[0.025, "CAGR"], "CAGR 97.5%": q.loc[0.975, "CAGR"],
            "MaxDD 2.5%(最差)": q.loc[0.025, "MaxDD"], "MaxDD 中位": q.loc[0.5, "MaxDD"]}


def probabilistic_sharpe(ret: pd.Series, sr_benchmark_daily: float = 0.0) -> float:
    """PSR（Bailey & López de Prado 2012）：考慮偏態、峰態與樣本長度後，真實 SR > 基準的機率。"""
    r = ret.dropna()
    sr = r.mean() / r.std()
    g3, g4 = stats.skew(r), stats.kurtosis(r, fisher=False)
    den = np.sqrt(max(1 - g3 * sr + (g4 - 1) / 4 * sr ** 2, 1e-12))
    return float(stats.norm.cdf((sr - sr_benchmark_daily) * np.sqrt(len(r) - 1) / den))


def expected_max_sharpe(var_sr_daily: float, n_trials: int) -> float:
    """N 次獨立試驗下，純運氣能得到的最大 SR 期望值（日頻）。"""
    if n_trials <= 1:
        return 0.0
    g = 0.5772156649
    return np.sqrt(var_sr_daily) * ((1 - g) * stats.norm.ppf(1 - 1 / n_trials)
                                    + g * stats.norm.ppf(1 - 1 / (n_trials * np.e)))


def deflated_sharpe(ret: pd.Series, var_sr_daily: float, n_trials: int) -> dict:
    sr0 = expected_max_sharpe(var_sr_daily, n_trials)
    return {"試驗次數 N": n_trials, "門檻 SR0(年化)": sr0 * np.sqrt(ANN),
            "觀察 SR(年化)": _sharpe(ret), "DSR": probabilistic_sharpe(ret, sr0)}


def newey_west_alpha(y: pd.Series, x: pd.Series, lags: int = 5) -> dict:
    """策略日報酬對市場回歸，HAC 標準誤（Newey-West）。"""
    d = pd.concat([y, x], axis=1).dropna()
    Y, X = d.iloc[:, 0].values, np.c_[np.ones(len(d)), d.iloc[:, 1].values]
    XtX_inv = np.linalg.inv(X.T @ X)
    b = XtX_inv @ X.T @ Y
    e = Y - X @ b
    Xe = X * e[:, None]
    S = Xe.T @ Xe
    for l in range(1, lags + 1):
        w = 1 - l / (lags + 1)
        G = Xe[l:].T @ Xe[:-l]
        S += w * (G + G.T)
    se = np.sqrt(np.diag(XtX_inv @ S @ XtX_inv))
    return {"年化alpha": b[0] * ANN, "alpha t值(NW)": b[0] / se[0], "beta": b[1], "beta t值": b[1] / se[1],
            "R²": 1 - e.var() / Y.var()}


# =====================================================================
# 報告
# =====================================================================
def _md(df: pd.DataFrame, pct_cols=(), fmt=".3f") -> str:
    d = df.copy()
    for c in d.columns:
        if c in pct_cols:
            d[c] = d[c].map(lambda v: "" if pd.isna(v) else f"{v:.2%}")
    return d.to_markdown(floatfmt=fmt)


def _plot(sw, bs_is, bs_oos, fy, cs, is_end, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(2, 2, figsize=(15, 10))

    a = ax[0, 0]
    labels, vals, cols, xs, x = [], [], [], [], 0
    for param, g in sw.groupby("param", sort=False):
        for _, r in g.iterrows():
            labels.append(f"{param}\n={r['value']}"); vals.append(r["IS_Sharpe"])
            cols.append("#1f5fa8" if r["base"] else "#9bb7d9"); xs.append(x); x += 1
        x += 0.8
    a.bar(xs, vals, color=cols)
    a.set_xticks(xs, labels, fontsize=6.5, rotation=90)
    a.axhline(0, color="k", lw=.5)
    a.set_title("Parameter sensitivity: IS net Sharpe (dark = base)"); a.grid(alpha=.3, axis="y")

    a = ax[0, 1]
    bins = np.linspace(min(bs_is["Sharpe"].min(), bs_oos["Sharpe"].min()),
                       max(bs_is["Sharpe"].max(), bs_oos["Sharpe"].max()), 60)
    a.hist(bs_is["Sharpe"], bins, alpha=.6, label="IS", color="#1f5fa8")
    a.hist(bs_oos["Sharpe"], bins, alpha=.6, label="OOS", color="#f2994a")
    a.axvline(0, color="k", lw=1)
    a.set_title("Block-bootstrap distribution of net Sharpe"); a.legend(); a.grid(alpha=.3)

    a = ax[1, 0]
    m = np.nanmax(np.abs(fy.values))
    im = a.imshow(fy.values, aspect="auto", cmap="RdBu_r", vmin=-m, vmax=m)
    a.set_yticks(range(len(fy)), fy.index, fontsize=7)
    a.set_xticks(range(fy.shape[1]), fy.columns, fontsize=8)
    if is_end.year in fy.columns:   # 樣本內/外分界：依日期在該年的位置畫線
        a.axvline(list(fy.columns).index(is_end.year) - 0.5 + is_end.dayofyear / 365, color="k", ls=":")
    a.set_title("Single-factor rank IC by year"); fig.colorbar(im, ax=a)

    a = ax[1, 1]
    c = cs["一致性"].sort_values()
    a.barh(range(len(c)), c.values, color=np.where(c.values >= 0.7, "#27ae60", "#c0392b"))
    a.set_yticks(range(len(c)), c.index, fontsize=7)
    a.axvline(0.7, color="k", ls="--", lw=.8)
    a.set_xlim(0.4, 1.0); a.set_title("Ridge coefficient sign consistency across retrains")
    a.grid(alpha=.3, axis="x")
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def run(cfg: Config):
    os.makedirs(cfg.out_dir, exist_ok=True)
    p, uni = load_data(cfg)
    base = run_strategy(cfg, p, uni)
    is_end, bt, ic = base["is_end"], base["bt"], base["ic"]
    is_m, oos_m = bt.index <= is_end, bt.index > is_end
    log.info("IS end = %s, alpha = %g", is_end.date(), base["alpha"])

    # ---- 1. 參數敏感度（只看 IS） ----
    log.info("[1/3] parameter sweep (IS only) ...")
    sw = parameter_sweep(cfg, p, uni, base)
    plateau = plateau_check(sw)

    # ---- 2. 穩定性 ----
    log.info("[2/3] stability ...")
    yearly = yearly_table(ic, bt, is_end, cfg.horizon)
    regime = regime_table(p, uni, ic, bt)
    fy = factor_yearly_ic(base["raw"], base["fwd"].unstack("symbol"))
    is_years = sorted({d.year for d in ic.index if d <= is_end})
    fcons = factor_sign_consistency(fy, is_years)
    cs = coef_stability(base["coefs"])
    _, pairs = factor_correlation(base["X"])
    decay = ic_decay(base["pred"], p, uni, cfg, is_end)

    # ---- 3. 統計可信度 ----
    log.info("[3/3] bootstrap / DSR / alpha ...")
    bs_is, bs_oos = block_bootstrap(bt["net_ret"][is_m]), block_bootstrap(bt["net_ret"][oos_m], seed=1)
    boot = pd.DataFrame({"IS": bootstrap_summary(bs_is), "OOS": bootstrap_summary(bs_oos)})
    trials = sw.drop_duplicates(["param", "value"])
    n_trials = len(trials) + len(cfg.alphas) - 1 + cfg.n_trials_extra
    var_sr = trials["daily_sr"].var()
    dsr = pd.DataFrame({
        "IS（被選中的設定）": deflated_sharpe(bt["net_ret"][is_m], var_sr, n_trials),
        "OOS": deflated_sharpe(bt["net_ret"][oos_m], var_sr, n_trials),
    })
    psr = {"IS": probabilistic_sharpe(bt["net_ret"][is_m]), "OOS": probabilistic_sharpe(bt["net_ret"][oos_m])}
    mkt = p["close"].pct_change(fill_method=None).where(uni.shift(1, fill_value=False)).mean(axis=1).reindex(bt.index)
    alpha_reg = pd.DataFrame({"IS": newey_west_alpha(bt["net_ret"][is_m], mkt[is_m]),
                              "OOS": newey_west_alpha(bt["net_ret"][oos_m], mkt[oos_m])})

    _plot(sw, bs_is, bs_oos, fy, cs, is_end, os.path.join(cfg.out_dir, "robustness.png"))
    sw.drop(columns="daily_sr").to_csv(os.path.join(cfg.out_dir, "param_sweep.csv"), index=False)

    # ---- 結論摘要（自動判定） ----
    flags = []
    if (plateau["判定"] != "✓ 高原").any():
        flags.append(f"參數非高原：{', '.join(plateau.index[plateau['判定'] != '✓ 高原'])}")
    unstable = cs.index[cs["一致性"] < 0.7].tolist()
    if unstable:
        flags.append(f"Ridge 係數符號不穩（<70%）：{len(unstable)} 個因子")
    if boot.loc["Sharpe 2.5%", "OOS"] <= 0:
        flags.append("OOS Sharpe 95% 信賴區間包含 0")
    if dsr.loc["DSR", "OOS"] < 0.95:
        flags.append(f"OOS DSR = {dsr.loc['DSR', 'OOS']:.2f} < 0.95（扣除多重試驗後不顯著）")
    if abs(alpha_reg.loc["alpha t值(NW)", "OOS"]) < 2:
        flags.append("OOS 對市場回歸後 alpha t 值 < 2（報酬可能主要來自 beta）")
    yr_oos = yearly[yearly["樣本"] != "IS"]
    if (yr_oos["IC均值"] <= 0).any():
        flags.append("有 OOS 年份 IC ≤ 0")
    verdict = "\n".join(f"- ⚠ {f}" for f in flags) if flags else "- ✓ 全部檢查通過"

    md = f"""# 穩健性報告

- 數據：**{cfg.source}**{'（合成數據，僅驗證流程）' if cfg.source == 'synthetic' else ''}；樣本內截止 **{is_end.date()}**；Ridge α = {base['alpha']:g}
- 參數掃描**只用樣本內**評估，OOS 不參與任何選擇
- 多重試驗次數 N = {n_trials}（掃描 {len(trials)} + α 候選 {len(cfg.alphas) - 1} + 手動申報 {cfg.n_trials_extra}，由 `Config.n_trials_extra` 設定）

## 自動判定
{verdict}

---
## 1. 參數敏感度（IS 淨 Sharpe）
{_md(plateau)}

<details><summary>完整掃描結果</summary>

{_md(sw.drop(columns='daily_sr'), pct_cols=('IS_CAGR', 'IS_MaxDD'))}
</details>

---
## 2. 穩定性
### 2a. 逐年表現（合成訊號）
{_md(yearly, pct_cols=('IC>0比例', '淨報酬'))}

### 2b. 市況分組（以當時資訊判定）
{_md(regime, pct_cols=('IC>0比例', '年化淨報酬'))}

### 2c. Ridge 係數符號一致性（{len(base['coefs'])} 次重訓）
{_md(cs, fmt='.4f')}

### 2d. 單因子逐年 IC 與方向一致性
{_md(fy.assign(**{'同號年份比例': fcons}), fmt='.3f')}

### 2e. 高度相關因子對（|ρ| ≥ 0.6，可考慮合併）
{_md(pairs.set_index(['因子A', '因子B'])) if len(pairs) else '無'}

### 2f. 訊號衰減（合成預測 vs 不同持有期）
{_md(decay, fmt='.4f')}

---
## 3. 統計可信度
### 3a. Block bootstrap（區塊 20 日，5000 次）
{_md(boot)}

### 3b. Probabilistic / Deflated Sharpe
PSR（SR>0 的機率）：IS {psr['IS']:.3f}，OOS {psr['OOS']:.3f}

{_md(dsr)}

DSR 衡量：在試過 N 種設定的前提下，觀察到的 Sharpe 超過「純運氣最大值 SR0」的機率；> 0.95 才算顯著。

### 3c. 對等權幣池回歸（Newey-West, 5 lags）
{_md(alpha_reg)}

![robustness](robustness.png)
"""
    with open(os.path.join(cfg.out_dir, "robustness.md"), "w") as fh:
        fh.write(md)
    print(md.split("![robustness]")[0])
    log.info("outputs → %s/robustness.md, robustness.png, param_sweep.csv", cfg.out_dir)
