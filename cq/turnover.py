"""降換手實驗：同一組預測，只改組合建構方式，比較換手、成本與淨績效。

  - rank 系列：原本的分位數選幣，調整調倉頻率、訊號平滑、緩衝帶
  - optimizer 系列：成本感知最佳化（μ = IC×σ×z、κ = 手續費+價差+衝擊），調整成本厭惡倍數與調倉頻率

選擇規則：只看 IS 淨 Sharpe；OOS 僅用於報告。
"""
from __future__ import annotations

import logging
import os
from dataclasses import replace

import numpy as np
import pandas as pd

from .config import Config
from .data import load_data
from .pipeline import run_strategy
from .portfolio import smooth_signal, build_targets
from .backtest import run_backtest

log = logging.getLogger(__name__)
ANN = 365


def variants(cfg: Config) -> dict[str, dict]:
    v = {
        "R0 現行（rank, 每3日）": {},
        "R1 rank, 每7日": dict(rebalance_every=7),
        "R2 rank, 平滑7日+緩衝0.3": dict(signal_smoothing=7, hold_buffer=0.30),
        "R3 R1+R2": dict(rebalance_every=7, signal_smoothing=7, hold_buffer=0.30),
    }
    for reb in (1, 3):
        for tc in (0.5, 1, 2, 4, 8):
            v[f"O 最佳化, 每{reb}日, 成本×{tc:g}"] = dict(portfolio_method="optimizer", rebalance_every=reb, tc_mult=tc)
    return v


def _stats(b: pd.DataFrame) -> dict:
    r = b["net_ret"]
    yrs = len(b) / ANN
    to = b["turnover"].sum() / yrs / 2
    gross = (b["long_exp"] + b["short_exp"]).mean()
    return {"淨Sharpe": r.mean() / r.std() * np.sqrt(ANN), "毛Sharpe": b["gross_ret"].mean() / b["gross_ret"].std() * np.sqrt(ANN),
            "年化淨報酬": r.mean() * ANN, "年化換手": to, "年化成本": -b["cost"].sum() / yrs,
            "年化資金費率": b["funding"].sum() / yrs, "平均持有天數": gross / (2 * to / ANN) if to > 0 else np.nan,
            "平均持倉數": b["n_pos"].mean()}


def run(cfg: Config):
    os.makedirs(cfg.out_dir, exist_ok=True)
    p, uni = load_data(cfg)
    base = run_strategy(cfg, p, uni)
    pred, ic, is_end = base["pred"], base["ic"], base["is_end"]

    rows, bts = {}, {}
    for name, kw in variants(cfg).items():
        c = replace(cfg, **kw)
        bt = run_backtest(build_targets(smooth_signal(pred, c), p, c, ic=ic), p, c)
        bts[name] = bt
        si, so = _stats(bt[bt.index <= is_end]), _stats(bt[bt.index > is_end])
        rows[name] = {**{f"IS {k}": v for k, v in si.items()}, **{f"OOS {k}": v for k, v in so.items()}}
        log.info("  %-28s IS Sharpe %5.2f  OOS Sharpe %5.2f  IS turnover %5.1fx", name,
                 si["淨Sharpe"], so["淨Sharpe"], si["年化換手"])
    tab = pd.DataFrame(rows).T
    best = tab["IS 淨Sharpe"].idxmax()

    _plot(bts, tab, best, is_end, os.path.join(cfg.out_dir, "turnover.png"))
    show = ["IS 淨Sharpe", "IS 毛Sharpe", "IS 年化換手", "IS 年化成本", "IS 平均持有天數",
            "OOS 淨Sharpe", "OOS 毛Sharpe", "OOS 年化換手", "OOS 年化成本", "OOS 年化淨報酬", "OOS 平均持倉數"]
    d = tab[show].copy()
    for c in d.columns:
        if "成本" in c or "報酬" in c:
            d[c] = d[c].map(lambda v: f"{v:.1%}")
        elif "換手" in c:
            d[c] = d[c].map(lambda v: f"{v:.1f}x")
        elif "天數" in c or "持倉數" in c:
            d[c] = d[c].map(lambda v: f"{v:.1f}")
        else:
            d[c] = d[c].map(lambda v: f"{v:.2f}")
    d.index = [f"**{i}** ⬅ IS 最佳" if i == best else i for i in d.index]
    r0 = "R0 現行（rank, 每3日）"
    md = f"""# 降換手實驗

- 數據：**{cfg.source}**；IS 截止 **{is_end.date()}**；同一組 Ridge 預測，只改組合建構
- 選擇規則：**只看 IS 淨 Sharpe** → 選出「{best}」；OOS 欄只用來報告
- 年化換手為單邊（買賣各算一半）；平均持有天數 ≈ 總曝險 ÷ 每日單邊換手

{d.to_markdown()}

**IS 最佳 vs 現行**：換手 {tab.loc[r0, 'IS 年化換手']:.1f}x → {tab.loc[best, 'IS 年化換手']:.1f}x（IS），
成本 {tab.loc[r0, 'IS 年化成本']:.1%} → {tab.loc[best, 'IS 年化成本']:.1%}（IS）；
OOS 淨 Sharpe {tab.loc[r0, 'OOS 淨Sharpe']:.2f} → {tab.loc[best, 'OOS 淨Sharpe']:.2f}

![turnover](turnover.png)
"""
    with open(os.path.join(cfg.out_dir, "turnover.md"), "w") as fh:
        fh.write(md)
    tab.to_csv(os.path.join(cfg.out_dir, "turnover.csv"))
    print(md.split("![turnover]")[0])
    return best, tab


def _plot(bts, tab, best, is_end, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.5))
    a = ax[0]
    for i, (name, r) in enumerate(tab.iterrows()):
        opt = name.startswith("O")
        a.scatter(r["IS 年化換手"], r["IS 淨Sharpe"], marker="o" if opt else "s",
                  color="#1f5fa8" if opt else "#d08a2c", s=60, zorder=3)
        a.scatter(r["OOS 年化換手"], r["OOS 淨Sharpe"], marker="o" if opt else "s",
                  facecolors="none", edgecolors="#1f5fa8" if opt else "#d08a2c", s=60, zorder=3)
        a.annotate(name.split(" ")[0] + (f" x{name.split('×')[-1]} d{name.split('每')[1][0]}" if opt else ""),
                   (r["IS 年化換手"], r["IS 淨Sharpe"]), fontsize=7, xytext=(4, 3), textcoords="offset points")
    a.axhline(0, color="k", lw=.5)
    a.set_xlabel("Annual one-way turnover (x)"); a.set_ylabel("Net Sharpe")
    a.set_title("Turnover vs net Sharpe (filled = IS, hollow = OOS; square = rank, circle = optimizer)")
    a.grid(alpha=.3)
    a = ax[1]
    for name, c in [("R0 現行（rank, 每3日）", "#d08a2c"), (best, "#1f5fa8")]:
        a.plot((1 + bts[name]["net_ret"]).cumprod(), color=c, lw=1.6, label="R0 current" if name.startswith("R0") else "IS-best")
    a.axvline(is_end, color="k", ls=":"); a.set_yscale("log"); a.legend(); a.grid(alpha=.3)
    a.set_title("Net NAV: current vs IS-selected")
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)
