"""評估層：績效指標、IC 分析、分層報酬、樣本內 / 樣本外對比、圖表。"""
from __future__ import annotations

import numpy as np
import pandas as pd

ANN = 365


def perf_stats(ret: pd.Series, bt: pd.DataFrame | None = None) -> dict:
    ret = ret.dropna()
    if len(ret) < 5:
        return {}
    nav = (1 + ret).cumprod()
    yrs = len(ret) / ANN
    cagr = nav.iloc[-1] ** (1 / yrs) - 1
    vol = ret.std() * np.sqrt(ANN)
    dd = nav / nav.cummax() - 1
    down = ret[ret < 0].std() * np.sqrt(ANN)
    out = {
        "CAGR": cagr, "年化波動": vol,
        "Sharpe": ret.mean() / ret.std() * np.sqrt(ANN) if ret.std() > 0 else np.nan,
        "Sortino": ret.mean() * ANN / down if down > 0 else np.nan,
        "最大回撤": dd.min(), "Calmar": cagr / abs(dd.min()) if dd.min() < 0 else np.nan,
        "日勝率": (ret > 0).mean(), "天數": len(ret),
    }
    if bt is not None:
        b = bt.loc[ret.index]
        out.update({
            "年化換手(單邊)": b["turnover"].sum() / yrs / 2,
            "年化成本拖累": -b["cost"].sum() / yrs,
            "年化資金費率": b["funding"].sum() / yrs,
            "毛報酬 Sharpe": b["gross_ret"].mean() / b["gross_ret"].std() * np.sqrt(ANN),
            "平均多頭曝險": b["long_exp"].mean(), "平均空頭曝險": b["short_exp"].mean(),
        })
    return out


def ic_stats(ic: pd.Series, horizon: int) -> dict:
    nov = ic.iloc[::horizon]                         # 非重疊樣本算 t 值
    return {"IC均值": ic.mean(), "IC標準差": ic.std(), "ICIR(非重疊)": nov.mean() / nov.std(),
            "t值(非重疊)": nov.mean() / nov.std() * np.sqrt(len(nov)), "IC>0比例": (ic > 0).mean()}


def quantile_returns(pred: pd.Series, fwd: pd.Series, q: int = 5) -> pd.Series:
    """依預測值分 q 組，各組平均未來 H 日報酬（bps）。"""
    df = pd.concat({"p": pred, "y": fwd}, axis=1).dropna()
    df["g"] = df.groupby(level="date")["p"].transform(
        lambda s: pd.qcut(s.rank(method="first"), q, labels=False) + 1 if len(s) >= q else np.nan)
    return df.groupby(["date", "g"])["y"].mean().groupby("g").mean() * 1e4


def factor_ic_table(raw: dict, fwd_wide: pd.DataFrame, is_end, horizon: int) -> pd.DataFrame:
    rows = {}
    for k, f in raw.items():
        ic = f.rank(axis=1).corrwith(fwd_wide.rank(axis=1), axis=1).dropna()
        a, b = ic[ic.index <= is_end], ic[ic.index > is_end]
        rows[k] = {"IS_IC": a.mean(), "IS_ICIR": a.iloc[::horizon].mean() / a.iloc[::horizon].std(),
                   "OOS_IC": b.mean(), "OOS_ICIR": b.iloc[::horizon].mean() / b.iloc[::horizon].std()}
    return pd.DataFrame(rows).T.sort_values("IS_ICIR", ascending=False)


def plot_report(bt, benches: dict, ic, qret_is, qret_oos, coefs, is_end, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(3, 2, figsize=(15, 13))
    a = ax[0, 0]
    a.plot(bt.index, bt["nav"], label="Strategy (net)", lw=1.6, color="#1f5fa8")
    a.plot(bt.index, (1 + bt["gross_ret"] + bt["funding"]).cumprod(), label="Strategy (before trading cost)",
           lw=1, ls="--", color="#1f5fa8", alpha=.6)
    for (name, s), col in zip(benches.items(), ["#888", "#d08a2c"]):
        a.plot(s.index, (1 + s).cumprod(), label=name, lw=1, color=col)
    a.axvspan(is_end, bt.index[-1], color="#f2c94c", alpha=.12, label="Out-of-sample")
    a.set_yscale("log"); a.set_title("NAV (log)"); a.legend(fontsize=8); a.grid(alpha=.3)

    a = ax[0, 1]
    dd = bt["nav"] / bt["nav"].cummax() - 1
    a.fill_between(dd.index, dd, 0, color="#c0392b", alpha=.4); a.set_title("Drawdown"); a.grid(alpha=.3)
    a.axvline(is_end, color="k", ls=":")

    a = ax[1, 0]
    a.bar(ic.index, ic, color="#999", width=1, alpha=.4)
    a.plot(ic.rolling(60).mean(), color="#1f5fa8", label="60d MA")
    a.axhline(0, color="k", lw=.5); a.axvline(is_end, color="k", ls=":")
    a.set_title("Daily rank IC of Ridge composite"); a.legend(); a.grid(alpha=.3)

    a = ax[1, 1]
    x = np.arange(len(qret_is))
    a.bar(x - .2, qret_is.values, .4, label="IS", color="#1f5fa8")
    a.bar(x + .2, qret_oos.reindex(qret_is.index).values, .4, label="OOS", color="#f2994a")
    a.set_xticks(x, [f"Q{int(i)}" for i in qret_is.index]); a.axhline(0, color="k", lw=.5)
    a.set_title("Mean fwd return by prediction quintile (bps)"); a.legend(); a.grid(alpha=.3, axis="y")

    a = ax[2, 0]
    im = a.imshow(coefs.T.values, aspect="auto", cmap="RdBu_r",
                  vmin=-np.abs(coefs.values).max(), vmax=np.abs(coefs.values).max())
    a.set_yticks(range(coefs.shape[1]), coefs.columns, fontsize=7)
    step = max(1, len(coefs) // 8)
    a.set_xticks(range(0, len(coefs), step), [d.strftime("%Y-%m") for d in coefs.index[::step]], fontsize=7)
    a.set_title("Ridge coefficients over time"); fig.colorbar(im, ax=a)

    a = ax[2, 1]
    a.plot(bt["long_exp"].rolling(10).mean(), label="Long gross", color="#27ae60")
    a.plot(-bt["short_exp"].rolling(10).mean(), label="Short gross", color="#c0392b")
    a2 = a.twinx(); a2.plot(bt["turnover"].rolling(30).sum(), color="#888", lw=.8, label="30d turnover")
    a.set_title("Exposure & turnover"); a.legend(loc="upper left"); a2.legend(loc="upper right"); a.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)
