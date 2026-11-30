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


# =====================================================================
# BTC 永續 beta 對沖實驗
# =====================================================================
def _beta(y: pd.Series, x: pd.Series) -> float:
    x = x.reindex(y.index).fillna(0)
    return float(np.cov(y, x)[0, 1] / x.var())


def run_hedge(cfg: Config):
    """同一組預測，比較「不對沖 vs BTC 永續對沖」對 beta、alpha 與淨績效的影響。"""
    os.makedirs(cfg.out_dir, exist_ok=True)
    p, uni = load_data(cfg)
    r = p["close"].pct_change(fill_method=None)
    mkt = r.where(uni.shift(1, fill_value=False)).mean(axis=1)
    btc = r[cfg.hedge_symbol]
    base = run_strategy(cfg, p, uni)
    is_end = base["is_end"]
    preds = {cfg.horizon: base}
    if cfg.horizon != 10:
        preds[10] = run_strategy(replace(cfg, horizon=10), p, uni, is_end=is_end)

    setups = [(cfg.horizon, "rank", {}), (cfg.horizon, "最佳化×8", dict(portfolio_method="optimizer", tc_mult=8)),
              (10, "rank", {}), (10, "最佳化×4", dict(portfolio_method="optimizer", tc_mult=4))]
    rows, navs = {}, {}
    for H, label, kw in setups:
        res = preds[H]
        for hedge in ("none", "btc"):
            c = replace(cfg, horizon=H, beta_hedge=hedge, **kw)
            tg = build_targets(smooth_signal(res["pred"], c), p, c, ic=res["ic"])
            bt = run_backtest(tg, p, c)
            name = f"H={H} {label}｜{'BTC 對沖' if hedge == 'btc' else '不對沖'}"
            navs[name] = bt
            row = {}
            for tag, m in [("IS", bt.index <= is_end), ("OOS", bt.index > is_end)]:
                b = bt[m]
                n, g = b["net_ret"], b["gross_ret"]
                bm = _beta(g, mkt)
                a = g - bm * mkt.reindex(g.index).fillna(0)
                row.update({f"{tag} 淨Sharpe": n.mean() / n.std() * np.sqrt(ANN),
                            f"{tag} 年化淨報酬": n.mean() * ANN,
                            f"{tag} beta(等權池)": bm, f"{tag} beta(BTC)": _beta(g, btc),
                            f"{tag} 選幣alpha Sharpe": a.mean() / a.std() * np.sqrt(ANN),
                            f"{tag} 最大回撤": ((1 + n).cumprod() / (1 + n).cumprod().cummax() - 1).min(),
                            f"{tag} BTC平均權重": b["btc_w"].mean(),
                            f"{tag} 年化成本": -b["cost"].sum() / (len(b) / ANN)})
            rows[name] = row
            log.info("  %-28s IS %5.2f  OOS %5.2f  OOS beta(EW) %+.2f", name, row["IS 淨Sharpe"],
                     row["OOS 淨Sharpe"], row["OOS beta(等權池)"])
    tab = pd.DataFrame(rows).T
    d = tab.copy()
    for c in d.columns:
        if "報酬" in c or "回撤" in c or "成本" in c:
            d[c] = d[c].map(lambda v: f"{v:.1%}")
        else:
            d[c] = d[c].map(lambda v: f"{v:+.2f}")
    cols_is = [c for c in d.columns if c.startswith("IS") and "BTC平均" not in c]
    cols_oos = [c for c in d.columns if c.startswith("OOS")]
    md = f"""# BTC 永續 beta 對沖

- 數據：**{cfg.source}**；IS 截止 **{is_end.date()}**；同一組預測，只差在是否加上 BTC 永續對沖
- 對沖：每次調倉估計組合對 BTC 的淨 beta（各幣 {cfg.hedge_beta_window} 日滾動 beta、往 1 收縮 {cfg.hedge_beta_shrink:.0%}），
  以 BTC 永續部位抵銷 {cfg.hedge_ratio:.0%}；對沖部位照常付手續費、衝擊、資金費率
- beta(等權池)／beta(BTC)：毛報酬對等權幣池／BTC 日報酬回歸的斜率；選幣 alpha = 毛報酬扣掉 beta×等權池
- H=10 的設定是看過先前 OOS 結果後才加入的，OOS 欄對它們不算乾淨的樣本外

## IS
{d[cols_is].to_markdown()}

## OOS
{d[cols_oos].to_markdown()}

![hedge](hedge.png)
"""
    _plot_hedge(navs, is_end, os.path.join(cfg.out_dir, "hedge.png"))
    with open(os.path.join(cfg.out_dir, "hedge.md"), "w") as fh:
        fh.write(md)
    tab.to_csv(os.path.join(cfg.out_dir, "hedge.csv"))
    print(md.split("![hedge]")[0])
    return tab


def _plot_hedge(navs, is_end, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(navs)
    fig, ax = plt.subplots(1, len(names) // 2, figsize=(5 * len(names) // 2, 4.2), sharey=True)
    for k, a in enumerate(np.atleast_1d(ax)):
        for name, c, ls in [(names[2 * k], "#888", "--"), (names[2 * k + 1], "#1f5fa8", "-")]:
            a.plot((1 + navs[name]["net_ret"]).cumprod(), color=c, ls=ls, lw=1.5,
                   label="BTC hedged" if "BTC 對沖" in name else "unhedged")
        t = names[2 * k].split("｜")[0].replace("最佳化", "optimizer ")
        a.set_title(t); a.axvline(is_end, color="k", ls=":"); a.set_yscale("log"); a.grid(alpha=.3); a.legend(fontsize=8)
    fig.suptitle("Net NAV: unhedged vs BTC-perp beta hedge (dotted line = IS end)")
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)
