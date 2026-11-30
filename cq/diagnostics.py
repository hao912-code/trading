"""診斷：預測能力在哪裡？為什麼賺不到？

  1. 多空腿歸因：每一腿的毛報酬、資金費率、交易成本、淨貢獻，以及多頭腿扣掉市場後的超額
  2. 流動性分組：在每日幣池內依 20 日成交額分三組，各組的 IC、多頭 alpha（前 20% − 組平均）、
     空頭 alpha（組平均 − 後 20%）
  3. 可放空性：被預測為最差 20% 的幣中，有多少是策略「可以空」的（流動性前段且當時有永續），
     可空 vs 不可空的未來超額報酬
  4. 限制拆解（ablation）：同一組預測，逐一放寬成本、空頭限制、多空對稱，看績效在哪一步消失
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


def _sharpe(r):
    r = r.dropna()
    return r.mean() / r.std() * np.sqrt(ANN) if len(r) > 5 and r.std() > 0 else np.nan


# =====================================================================
# 1. 多空腿歸因
# =====================================================================
def leg_attribution(bt: pd.DataFrame, mkt: pd.Series, is_end) -> pd.DataFrame:
    rows = {}
    for tag, m in [("IS", bt.index <= is_end), ("OOS", bt.index > is_end)]:
        b, mk = bt[m], mkt.reindex(bt.index)[m].fillna(0)
        for leg, sgn in [("多頭腿", 1), ("空頭腿", -1)]:
            k = "long" if sgn > 0 else "short"
            g, f, c = b[f"{k}_gross"], b[f"{k}_funding"], b[f"{k}_cost"]
            # 回歸估計該腿對等權幣池的 beta；alpha = 扣掉 beta×市場後剩下的選幣報酬
            beta = np.cov(g, mk)[0, 1] / mk.var()
            alpha = g - beta * mk
            rows[(tag, leg)] = {
                "平均曝險": b[f"{k}_exp"].mean(),
                "年化毛報酬": g.mean() * ANN, "年化資金費率": f.mean() * ANN,
                "年化交易成本": c.mean() * ANN, "年化淨貢獻": (g + f + c).mean() * ANN,
                "對市場beta": beta, "年化選幣alpha(毛)": alpha.mean() * ANN, "alpha Sharpe": _sharpe(alpha),
            }
    return pd.DataFrame(rows).T


# =====================================================================
# 2 & 3. 流動性分組 / 可放空性
# =====================================================================
def _panel(pred, fwd, adv, shortable, cfg: Config) -> pd.DataFrame:
    df = pd.concat({"p": pred, "y": fwd}, axis=1).dropna()
    d = df.index.get_level_values("date")
    s = df.index.get_level_values("symbol")
    df["adv"] = adv.stack(future_stack=True).reindex(df.index).values
    df["perp"] = shortable.stack(future_stack=True).reindex(df.index).fillna(False).astype(bool).values
    g = df.groupby(level="date")
    df["adv_pct"] = g["adv"].rank(pct=True)
    df["liq"] = pd.cut(df["adv_pct"], [0, 1 / 3, 2 / 3, 1.0], labels=["低流動性", "中流動性", "高流動性"])
    df["p_pct"] = g["p"].rank(pct=True)
    # 策略實際能空的條件：流動性前 short_liquidity_pct 且當時有永續
    df["can_short"] = (df["adv_pct"] >= 1 - cfg.short_liquidity_pct) & df["perp"]
    return df


def liquidity_buckets(df: pd.DataFrame, is_end, q: float = 0.2) -> pd.DataFrame:
    rows = {}
    for tag, m in [("IS", df.index.get_level_values("date") <= is_end),
                   ("OOS", df.index.get_level_values("date") > is_end)]:
        sub = df[m]
        for liq, g in sub.groupby("liq", observed=True):
            gd = g.groupby(level="date")
            ic = gd.apply(lambda x: x["p"].rank().corr(x["y"].rank()) if len(x) >= 5 else np.nan).dropna()
            pr = gd["p"].rank(pct=True)
            ym = gd["y"].transform("mean")
            ex = g["y"] - ym
            top = ex[pr >= 1 - q].groupby(level="date").mean()
            bot = ex[pr <= q].groupby(level="date").mean()
            rows[(tag, liq)] = {"每日幣數": gd.size().mean(), "IC均值": ic.mean(),
                                "多頭alpha(bps)": top.mean() * 1e4, "空頭alpha(bps)": -bot.mean() * 1e4,
                                "多空價差(bps)": (top.mean() - bot.mean()) * 1e4,
                                "組內平均報酬(bps)": g.groupby(level="date")["y"].mean().mean() * 1e4}
    return pd.DataFrame(rows).T


def shortability(df: pd.DataFrame, is_end, q: float = 0.2) -> pd.DataFrame:
    """預測最差 q 的幣：可空 vs 不可空，各自的未來超額報酬（相對當日幣池平均）。"""
    rows = {}
    for tag, m in [("IS", df.index.get_level_values("date") <= is_end),
                   ("OOS", df.index.get_level_values("date") > is_end)]:
        sub = df[m].copy()
        sub["ex"] = sub["y"] - sub.groupby(level="date")["y"].transform("mean")
        bot = sub[sub["p_pct"] <= q]
        top = sub[sub["p_pct"] >= 1 - q]
        for name, g in [("最差20%：可空", bot[bot["can_short"]]), ("最差20%：不可空", bot[~bot["can_short"]]),
                        ("最佳20%（多頭候選）", top)]:
            daily = g.groupby(level="date")["ex"].mean()
            rows[(tag, name)] = {"佔該組比例": len(g) / max(len(bot if "最差" in name else top), 1),
                                 "平均超額(bps)": daily.mean() * 1e4,
                                 "中位數超額(bps)": g["ex"].median() * 1e4,
                                 "平均流動性分位": g["adv_pct"].mean()}
    return pd.DataFrame(rows).T


# =====================================================================
# 4. 限制拆解
# =====================================================================
ABLATIONS = [
    ("① 現行策略", {}),
    ("② ①＋零交易成本", dict(fee_bps=0, half_spread_bps=0, impact_coef=0)),
    ("③ ①＋零資金費率", dict(_no_funding=True)),
    ("④ ①＋空頭不限流動性/永續", dict(short_liquidity_pct=1.0, short_requires_perp=False)),
    ("⑤ ①＋多空對稱(空頭1.0、後20%)", dict(short_gross=1.0, short_quantile=0.2)),
    ("⑥ ④＋⑤", dict(short_liquidity_pct=1.0, short_requires_perp=False, short_gross=1.0, short_quantile=0.2)),
    ("⑦ ⑥＋零成本＋零資金費率（理論上限）", dict(short_liquidity_pct=1.0, short_requires_perp=False, short_gross=1.0,
                                       short_quantile=0.2, fee_bps=0, half_spread_bps=0, impact_coef=0,
                                       _no_funding=True)),
    ("⑧ 只做多頭腿（空頭 0）", dict(short_gross=0.0)),
]


def ablation(cfg: Config, p: dict, pred: pd.Series, mkt: pd.Series, is_end, ic=None) -> pd.DataFrame:
    rows = {}
    for name, kw in ABLATIONS:
        kw = dict(kw)
        no_f = kw.pop("_no_funding", False)
        c = replace(cfg, **kw)
        pp = dict(p)
        if c.short_requires_perp is False:
            pp["shortable"] = p["close"].notna()
        if no_f:
            pp["funding"] = p["funding"] * 0
        bt = run_backtest(build_targets(smooth_signal(pred, c), pp, c, ic=ic), pp, c)
        row = {}
        for tag, m in [("IS", bt.index <= is_end), ("OOS", bt.index > is_end)]:
            r = bt["net_ret"][m]
            beta = np.cov(r, mkt.reindex(r.index).fillna(0))[0, 1] / mkt.reindex(r.index).fillna(0).var()
            row.update({f"{tag} Sharpe": _sharpe(r), f"{tag} 年化報酬": r.mean() * ANN, f"{tag} beta": beta})
        rows[name] = row
        log.info("  ablation %-30s OOS Sharpe %.2f", name, row["OOS Sharpe"])
    return pd.DataFrame(rows).T


# =====================================================================
def _plot(bt, is_end, liq, abl, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(1, 3, figsize=(18, 5.2))

    a = ax[0]
    for col, lab, c in [("long_gross", "Long gross", "#27ae60"), ("short_gross", "Short gross", "#c0392b"),
                        ("funding", "Funding", "#8e44ad"), ("cost", "Trading cost", "#7f8c8d")]:
        a.plot(bt[col].cumsum(), label=lab, color=c, lw=1.4)
    a.plot(bt["net_ret"].cumsum(), label="Net", color="k", lw=1.8)
    a.axvline(is_end, color="k", ls=":"); a.axhline(0, color="k", lw=.5)
    a.set_title("Cumulative PnL by component (sum of daily returns)"); a.legend(fontsize=8); a.grid(alpha=.3)

    a = ax[1]
    lab = ["低流動性", "中流動性", "高流動性"]
    en = {"低流動性": "Low liq", "中流動性": "Mid liq", "高流動性": "High liq"}
    x = np.arange(3)
    for i, (tag, leg, c) in enumerate([("OOS", "多頭alpha(bps)", "#27ae60"), ("OOS", "空頭alpha(bps)", "#c0392b"),
                                       ("IS", "多頭alpha(bps)", "#a9dfbf"), ("IS", "空頭alpha(bps)", "#f5b7b1")]):
        vals = [liq.loc[(tag, l), leg] if (tag, l) in liq.index else np.nan for l in lab]
        a.bar(x + (i - 1.5) * 0.2, vals, 0.2, color=c,
              label=f"{tag} {'long' if '多頭' in leg else 'short'} alpha")
    a.set_xticks(x, [en[l] for l in lab]); a.axhline(0, color="k", lw=.5)
    a.set_title("Alpha per 3 days by liquidity tercile (bps)"); a.legend(fontsize=8); a.grid(alpha=.3, axis="y")

    a = ax[2]
    y = np.arange(len(abl))
    a.barh(y + 0.2, abl["IS Sharpe"], 0.4, color="#9bb7d9", label="IS")
    a.barh(y - 0.2, abl["OOS Sharpe"], 0.4, color="#f2994a", label="OOS")
    a.set_yticks(y, [f"({i + 1})" for i in range(len(abl))]); a.invert_yaxis()
    a.axvline(0, color="k", lw=.5); a.set_title("Ablation: net Sharpe (see report for labels)")
    a.legend(); a.grid(alpha=.3, axis="x")
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def _md(df, pct=(), bps_fmt=".1f"):
    d = df.copy()
    for c in d.columns:
        if c in pct:
            d[c] = d[c].map(lambda v: "" if pd.isna(v) else f"{v:.2%}")
        elif "bps" in c:
            d[c] = d[c].map(lambda v: "" if pd.isna(v) else f"{v:{bps_fmt}}")
        else:
            d[c] = d[c].map(lambda v: "" if pd.isna(v) else f"{v:.3f}")
    if isinstance(d.index, pd.MultiIndex):
        d.index = [f"{a} {b}" for a, b in d.index]
    return d.to_markdown()


def run(cfg: Config):
    os.makedirs(cfg.out_dir, exist_ok=True)
    p, uni = load_data(cfg)
    res = run_strategy(cfg, p, uni)
    bt, is_end, pred, fwd = res["bt"], res["is_end"], res["pred"], res["fwd"]
    mkt = p["close"].pct_change(fill_method=None).where(uni.shift(1, fill_value=False)).mean(axis=1)

    log.info("[1/4] leg attribution ...")
    legs = leg_attribution(bt, mkt, is_end)
    log.info("[2/4] liquidity buckets ...")
    adv = p["quote_volume"].rolling(20, min_periods=10).mean()
    df = _panel(pred, fwd, adv, p["shortable"], cfg)
    liq = liquidity_buckets(df, is_end)
    log.info("[3/4] shortability ...")
    sh = shortability(df, is_end)
    log.info("[4/4] ablation ...")
    abl = ablation(cfg, p, pred, mkt, is_end, ic=res["ic"])
    _plot(bt, is_end, liq, abl, os.path.join(cfg.out_dir, "diagnostics.png"))

    pct = ("平均曝險",)
    md = f"""# 診斷：預測能力在哪裡、為什麼賺不到

- 數據：**{cfg.source}**；IS 截止 **{is_end.date()}**；因子 {len(res['factors'])} 個；模型 {cfg.model_type}
- 「alpha」= 預測前/後 20% 的幣，未來 {cfg.horizon} 日報酬相對**同組平均**的超額（bps，每 {cfg.horizon} 日）；未扣成本
- 「可空」= 流動性在當日幣池前 {cfg.short_liquidity_pct:.0%} 且當時有永續合約（策略實際的空頭限制）

## 1. 多空腿歸因（年化，佔總資金）
{_md(legs, pct=('年化毛報酬', '年化資金費率', '年化交易成本', '年化淨貢獻', '年化選幣alpha(毛)'))}

「對市場beta」為該腿日報酬對等權幣池回歸的斜率（空頭腿為負）；「選幣alpha」= 毛報酬 − beta × 等權幣池報酬，未扣成本與資金費率。

## 2. 流動性分組（每日在幣池內依 20 日成交額三等分）
{_md(liq)}

## 3. 預測最差 / 最佳 20% 的幣：可空 vs 不可空
{_md(sh, pct=('佔該組比例',))}

## 4. 限制拆解（同一組預測，只改組合與成本假設）
{_md(abl, pct=('IS 年化報酬', 'OOS 年化報酬'))}

![diagnostics](diagnostics.png)
"""
    with open(os.path.join(cfg.out_dir, "diagnostics.md"), "w") as fh:
        fh.write(md)
    print(md.split("![diagnostics]")[0])
    log.info("outputs → %s/diagnostics.md, diagnostics.png", cfg.out_dir)
