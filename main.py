"""加密貨幣多因子量化模型 — 主流程

用法:
  python main.py backtest                             # Binance 歷史數據庫（含已下架幣，無倖存者偏差）回測
  python main.py register                             # 在 IS 選出 H=20 候選並凍結登記、設定鎖箱期起點
  python main.py paper                                # 紙上交易記錄（只追加）→ paper/*.csv，排程每日執行
  python main.py health                               # 顯示最新健康檢查；有失敗則以非零代碼結束（不含績效）
  python main.py snapshot                             # 抓 order book，記錄真實價差/深度/滑價 → costdata/
  python main.py costs                                # 實測成本 vs 回測成本模型
  python main.py lockbox                              # 鎖箱期滿 180 天後，用登記設定評估一次
  python main.py hedge                                # BTC 永續 beta 對沖 vs 不對沖
  python main.py turnover                             # 降換手實驗（rank 參數 vs 成本感知最佳化器）
  python main.py diagnose                             # 多空腿歸因 / 流動性分組 / 可放空性 / 限制拆解
  python main.py bias                                 # 比較 point-in-time 幣池 vs 倖存者幣池，量化偏差
  python main.py backtest --source synthetic          # 無網路時用合成數據驗證管線
  python main.py robust                               # 參數敏感度 / 穩定性 / bootstrap + DSR
  python main.py signal   --source binance            # 產生最新目標部位（dry-run 下單單）
  python main.py signal --registered                  # 紙上交易：登記候選的最新目標部位（與鎖箱評估同一流程）
  python main.py signal --registered --execute        # 送到測試網（需 API key）；分批限價、風控、成交紀錄
  python main.py signal --flatten                     # 緊急全部平倉並停機（刪除 live/KILL 才能恢復）
"""
from __future__ import annotations

import argparse
import json
import logging
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from cq.config import Config, setup
from cq.data import load_data
from cq.factors import build_dataset
from cq.model import walk_forward, daily_ic, select_alpha
from cq.portfolio import smooth_signal, build_targets, signal_to_weights
from cq.backtest import run_backtest
from cq.pipeline import run_strategy
from cq import robustness, diagnostics, turnover, lockbox, paper, monitor, costdata
from cq import evaluation as ev

log = logging.getLogger("main")


def fmt_table(d: dict[str, dict]) -> str:
    df = pd.DataFrame(d)
    def f(v, k):
        if isinstance(v, (int, np.integer)) or k == "天數":
            return f"{int(v)}"
        if k in ("Sharpe", "Sortino", "Calmar", "毛報酬 Sharpe", "ICIR(非重疊)", "t值(非重疊)"):
            return f"{v:.2f}"
        if k in ("平均多頭曝險", "平均空頭曝險", "年化換手(單邊)"):
            return f"{v:.2f}x"
        if k.startswith("IC"):
            return f"{v:.4f}"
        return f"{v:.2%}"
    lines = ["| 指標 | " + " | ".join(df.columns) + " |", "|---" * (len(df.columns) + 1) + "|"]
    for k, row in df.iterrows():
        lines.append(f"| {k} | " + " | ".join("" if pd.isna(v) else f(v, k) for v in row) + " |")
    return "\n".join(lines)


def _cmp_md(cmp: pd.DataFrame) -> str:
    d = cmp.copy()
    for c in d.columns:
        if "CAGR" in c or "回撤" in c:
            d[c] = d[c].map(lambda v: f"{v:.2%}")
        elif "IC" in c and "ICIR" not in c:
            d[c] = d[c].map(lambda v: f"{v:.4f}")
        else:
            d[c] = d[c].map(lambda v: f"{v:.2f}")
    return d.to_markdown()


def backtest(cfg: Config):
    os.makedirs(cfg.out_dir, exist_ok=True)
    p, uni = load_data(cfg)

    # ---- 1~4. 因子 → IS 內選 alpha → walk-forward 預測 → 訊號 → 回測 ----
    ds = build_dataset(p, uni, cfg)                       # 全部因子，供模型對照共用
    res = run_strategy(cfg, p, uni, dataset=ds)
    X, y, fwd, raw = res["X"], res["y"], res["fwd"], res["raw"]
    is_end, alpha, alpha_tab = res["is_end"], res["alpha"], res["alpha_tab"]
    pred, coefs, ic, targets, bt = res["pred"], res["coefs"], res["ic"], res["targets"], res["bt"]
    log.info("samples=%d  factors=%d  IS end=%s", len(X), X.shape[1], is_end.date())
    bt.to_csv(os.path.join(cfg.out_dir, "backtest_daily.csv"))

    # ---- 5. 評估 ----
    r = p["close"].pct_change(fill_method=None)
    btc = "BTCUSDT" if "BTCUSDT" in r.columns else r.columns[0]   # 精確比對，避免抓到 BTCST、BTCDOM
    benches = {"BTC buy&hold": r[btc].reindex(bt.index).fillna(0),
               "EW universe (daily rebal)": r.where(uni.shift(1, fill_value=False)).mean(axis=1).reindex(bt.index).fillna(0)}
    is_m, oos_m = bt.index <= is_end, bt.index > is_end
    perf = {"策略 IS": ev.perf_stats(bt["net_ret"][is_m], bt),
            "策略 OOS": ev.perf_stats(bt["net_ret"][oos_m], bt),
            "策略 全期": ev.perf_stats(bt["net_ret"], bt),
            "BTC OOS": ev.perf_stats(benches["BTC buy&hold"][oos_m]),
            "等權幣池 OOS": ev.perf_stats(benches["EW universe (daily rebal)"][oos_m])}
    ics = {"IS": ev.ic_stats(ic[ic.index <= is_end], cfg.horizon),
           "OOS": ev.ic_stats(ic[ic.index > is_end], cfg.horizon)}
    pin, pout = pred[pred.index.get_level_values(0) <= is_end], pred[pred.index.get_level_values(0) > is_end]
    q_is, q_oos = ev.quantile_returns(pin, fwd), ev.quantile_returns(pout, fwd)
    fwd_wide = fwd.unstack("symbol")
    ftab = ev.factor_ic_table(raw, fwd_wide, is_end, cfg.horizon)

    # 市場 beta（OOS）
    oos_beta = np.cov(bt["net_ret"][oos_m], benches["EW universe (daily rebal)"][oos_m])[0, 1] / \
        benches["EW universe (daily rebal)"][oos_m].var()

    # 成本敏感度（OOS）：手續費 ×0, ×1, ×2
    sens = {}
    for mult in (0, 1, 2):
        c2 = Config(**{**cfg.to_dict(), "fee_bps": cfg.fee_bps * mult,
                       "half_spread_bps": cfg.half_spread_bps * mult, "impact_coef": cfg.impact_coef * mult})
        b2 = run_backtest(targets, p, c2)
        s = ev.perf_stats(b2["net_ret"][b2.index > is_end])
        sens[f"成本×{mult}"] = {"Sharpe": s["Sharpe"], "CAGR": s["CAGR"], "最大回撤": s["最大回撤"]}

    # ---- 模型對照：同一切點、同一組合規則，只換因子合成方式 ----
    from dataclasses import replace
    log.info("model comparison ...")
    variants = {
        f"Ridge（{len(res['factors'])} 因子，主模型）": res,
        f"Ridge（全部 {ds[0].shape[1]} 因子，不刪相關）": run_strategy(replace(cfg, drop_correlated=False), p, uni,
                                                                 dataset=ds, is_end=is_end),
        "等權重（訓練窗 IC 定方向）": run_strategy(replace(cfg, model_type="ew_sign"), p, uni, dataset=ds,
                                          is_end=is_end, factors=res["factors"]),
        "等權重（先驗方向）": run_strategy(replace(cfg, model_type="ew_prior"), p, uni, dataset=ds,
                                     is_end=is_end, factors=res["factors"]),
    }
    cmp_rows = {}
    for name, v in variants.items():
        b, i = v["bt"], v["ic"]
        si, so = ev.perf_stats(b["net_ret"][b.index <= is_end], b), ev.perf_stats(b["net_ret"][b.index > is_end], b)
        io = i[i.index > is_end]
        cmp_rows[name] = {"IS IC": i[i.index <= is_end].mean(), "OOS IC": io.mean(),
                          "OOS ICIR(非重疊)": io.iloc[::cfg.horizon].mean() / io.iloc[::cfg.horizon].std(),
                          "IS Sharpe": si["Sharpe"], "OOS Sharpe": so["Sharpe"], "OOS 毛Sharpe": so["毛報酬 Sharpe"],
                          "OOS CAGR": so["CAGR"], "OOS 最大回撤": so["最大回撤"], "OOS 年化換手": so["年化換手(單邊)"]}
    cmp = pd.DataFrame(cmp_rows).T
    base_name = list(variants)[0]
    ew_best = cmp.loc[[k for k in cmp.index if k.startswith("等權重")], "IS Sharpe"].idxmax()   # 只用 IS 挑代表
    ridge_wins = cmp.loc[base_name, "OOS Sharpe"] > cmp.loc[ew_best, "OOS Sharpe"]
    cmp_verdict = (f"Ridge OOS Sharpe {cmp.loc[base_name, 'OOS Sharpe']:.2f} vs 等權重基準（{ew_best}，依 IS 選出）"
                   f" {cmp.loc[ew_best, 'OOS Sharpe']:.2f} → " +
                   ("Ridge 有增加價值" if ridge_wins else "**Ridge 沒有贏過等權重，建議改用較簡單的等權重合成**"))
    ftab_sel = res["factor_tab"]

    ev.plot_report(bt, benches, ic, q_is, q_oos, coefs, is_end, os.path.join(cfg.out_dir, "report.png"))
    mean_coef = coefs.mean().sort_values()

    md = f"""# 加密貨幣多因子模型回測報告

- 數據來源：**{cfg.source}**{'（合成數據，僅驗證流程）' if cfg.source == 'synthetic' else ''}
- 期間：{bt.index[0].date()} ~ {bt.index[-1].date()}；樣本內截止 **{is_end.date()}**，之後為樣本外
- 幣種數 {p['close'].shape[1]}，平均可交易幣池 {uni.loc[bt.index].sum(axis=1).mean():.1f}
- 標籤：未來 {cfg.horizon} 日報酬（rank-gauss），執行延遲 {cfg.exec_lag} 日，每 {cfg.rebalance_every} 日調倉
- Ridge α = **{alpha:g}**（只在 IS 以 walk-forward ICIR 選出），訓練窗 {cfg.train_window} 日、每 {cfg.retrain_every} 日重訓、purge {cfg.horizon + cfg.exec_lag} 日
- 組合：多 前{cfg.long_quantile:.0%}（總曝險 {cfg.long_gross}）／空 後{cfg.short_quantile:.0%} 且限流動性前{cfg.short_liquidity_pct:.0%}（總曝險 {cfg.short_gross}），單一上限 {cfg.max_weight:.0%}
- Beta 對沖：**{cfg.beta_hedge}**{f'（{cfg.hedge_symbol} 永續，{cfg.hedge_beta_window} 日 beta、收縮 {cfg.hedge_beta_shrink:.0%}、對沖比例 {cfg.hedge_ratio:.0%}）' if cfg.beta_hedge != 'none' else ''}
- 成本：手續費 {cfg.fee_bps}bps + 半價差 {cfg.half_spread_bps}bps + 衝擊 {cfg.impact_coef}·√(交易額/ADV)，資金規模 {cfg.capital:,.0f} USDT；永續資金費率計入

## 績效
{fmt_table(perf)}

OOS 對等權幣池 beta：**{oos_beta:.2f}**（{'已用 BTC 永續對沖淨 beta；對等權幣池仍可能有殘餘 beta，因山寨幣對 BTC 的 beta 不等於 1' if cfg.beta_hedge != 'none' else '未對沖：多空不對稱 → 帶淨多頭曝險'}）

## 模型對照（等權重基準）
{_cmp_md(cmp)}

{cmp_verdict}

## 合成訊號 IC
{fmt_table(ics)}

## 預測分 5 組之平均未來 {cfg.horizon} 日報酬（bps）
| 組別 | {' | '.join(f'Q{int(i)}' for i in q_is.index)} |
|---{'|---' * len(q_is)}|
| IS | {' | '.join(f'{v:.1f}' for v in q_is.values)} |
| OOS | {' | '.join(f'{v:.1f}' for v in q_oos.reindex(q_is.index).values)} |

## OOS 成本敏感度
{fmt_table(sens)}

## Ridge 超參數選擇（僅 IS）
{alpha_tab.to_markdown(floatfmt='.4f')}

## 高相關因子刪除（僅用 IS；|ρ| ≥ {cfg.corr_threshold}，保留 |ICIR| 較高者）
{ftab_sel.to_markdown(floatfmt='.4f') if ftab_sel is not None else '未啟用（drop_correlated=False）'}

## 單因子 rank IC（IS 排序；OOS 欄僅供參考，未參與任何選擇）
{ftab.to_markdown(floatfmt='.4f')}

## Ridge 平均係數
{mean_coef.to_frame('coef').to_markdown(floatfmt='.4f')}

![report](report.png)
"""
    with open(os.path.join(cfg.out_dir, "report.md"), "w") as fh:
        fh.write(md)
    with open(os.path.join(cfg.out_dir, "summary.json"), "w") as fh:
        json.dump({"config": cfg.to_dict(), "alpha": alpha, "factors": res["factors"], "perf": perf, "ic": ics, "oos_beta": oos_beta},
                  fh, ensure_ascii=False, indent=2, default=float)
    print(md.split("## Ridge 超參數")[0])
    log.info("outputs → %s/", cfg.out_dir)


def survivorship_bias(cfg: Config):
    """同一份數據、同一套模型，只換幣池建構方式，量化倖存者偏差。"""
    from dataclasses import replace
    os.makedirs(cfg.out_dir, exist_ok=True)
    rows, is_end = {}, None
    for mode, label in [("survivor", "倖存者幣池（有偏）"), ("pit", "Point-in-time 幣池")]:
        c = replace(cfg, universe_mode=mode)
        p, uni = load_data(c)
        res = run_strategy(c, p, uni, is_end=is_end)
        is_end = res["is_end"]                    # 兩者用同一個 IS/OOS 切點
        bt, ic = res["bt"], res["ic"]
        ever = uni.any()
        row = {"曾入池幣數": int(ever.sum()),
               "其中已下架": int((ever & p["close"].iloc[-1].isna()).sum()),
               "平均幣池大小": uni.loc[bt.index].sum(axis=1).mean(),
               "Ridge α": res["alpha"], "下架強制出場次數": int(bt["n_delisted"].sum())}
        for tag, m in [("IS", bt.index <= is_end), ("OOS", bt.index > is_end)]:
            s = ev.perf_stats(bt["net_ret"][m], bt)
            i = ic[ic.index <= is_end] if tag == "IS" else ic[ic.index > is_end]
            row.update({f"{tag} Sharpe": s["Sharpe"], f"{tag} CAGR": s["CAGR"],
                        f"{tag} 最大回撤": s["最大回撤"], f"{tag} IC": i.mean()})
        # 等權幣池本身的報酬：直接反映「選池」帶來的偏差
        ew = p["close"].pct_change(fill_method=None).where(uni.shift(1, fill_value=False)).mean(axis=1)
        row["等權幣池 CAGR"] = (1 + ew.reindex(bt.index).fillna(0)).prod() ** (365 / len(bt)) - 1
        rows[label] = row
    df = pd.DataFrame(rows)
    df["偏差（有偏 − PIT）"] = df.iloc[:, 0] - df.iloc[:, 1]
    def f(k, v):
        if pd.isna(v): return ""
        if any(x in k for x in ("CAGR", "回撤")): return f"{v:.2%}"
        if "IC" in k: return f"{v:.4f}"
        if "Sharpe" in k or "大小" in k: return f"{v:.2f}"
        return f"{v:g}"
    lines = ["| 指標 | " + " | ".join(df.columns) + " |", "|---" * (df.shape[1] + 1) + "|"]
    lines += [f"| {k} | " + " | ".join(f(k, v) for v in r) + " |" for k, r in df.iterrows()]
    md = f"# 倖存者偏差量化\n\n數據：**{cfg.source}**；IS 截止 {is_end.date()}\n\n" + "\n".join(lines) + "\n"
    open(os.path.join(cfg.out_dir, "survivorship_bias.md"), "w").write(md)
    print(md)


def registered_signal(lockbox_dir: str, execute: bool, live: bool):
    """紙上交易／實盤：用登記凍結的設定、α 與因子，跑與鎖箱評估完全相同的流程，取最新一期目標權重。"""
    reg = json.load(open(os.path.join(lockbox_dir, "registration.json")))
    c = Config(**{**reg["config"], "alphas": tuple(reg["config"]["alphas"])})
    if lockbox.config_hash(c) != reg["config_hash"]:
        raise SystemExit("設定雜湊不符：registration.json 可能被修改過")
    p, uni = load_data(c, allow_lockbox=True)
    res = run_strategy(c, p, uni, alpha=reg["frozen_alpha"], is_end=pd.Timestamp(reg["is_end"]),
                       factors=reg["frozen_factors"])
    tg = res["targets"]
    d = tg.index[-1]
    last = p["close"].index[-1]
    nxt = d + pd.Timedelta(days=c.rebalance_every)
    w = tg.loc[d]
    w = w[w.abs() > 1e-6].sort_values(ascending=False)
    print(f"\n=== 登記候選 {reg['candidate']}（{reg['variant']}）｜數據至 {last.date()} ===")
    print(f"最新調倉訊號日 {d.date()}（{c.exec_lag} 日後收盤執行）；下一次訊號日 {nxt.date()}")
    if d < last:
        print("今天不是調倉日：維持既有部位，以下為目前應持有的目標權重")
    print(w.round(4).to_frame("weight").to_string())
    print(f"多頭 {w[w > 0].sum():.2f}  空頭 {-w[w < 0].sum():.2f}（含 {c.hedge_symbol} 對沖 {w.get(c.hedge_symbol, 0):+.3f}）")
    execute_targets(w, p, last, c, execute, live)


def live_signal(cfg: Config, execute: bool, live: bool):
    """用全部已實現標籤重新訓練，對最新一日產生目標權重與下單單。"""
    p, uni = load_data(cfg, allow_lockbox=True)          # 實盤需要最新數據
    X, y, fwd, _ = build_dataset(p, uni, cfg)
    dates = X.index.get_level_values("date")
    last = dates.max()
    purge = pd.Timedelta(days=cfg.horizon + cfg.exec_lag)
    tr = y.notna() & (dates <= last - purge) & (dates > last - purge - pd.Timedelta(days=cfg.train_window))
    alpha = float(np.median(cfg.alphas))
    sp = os.path.join(cfg.out_dir, "summary.json")
    factors = list(X.columns)
    if os.path.exists(sp):
        js = json.load(open(sp))
        alpha, factors = js["alpha"], js.get("factors", factors)   # 沿用回測時在 IS 選出的 α 與因子
    X = X[factors]
    from cq.model import fit_coefs
    coef, b0 = fit_coefs(X[tr].values, y[tr].values, cfg.model_type, alpha)
    recent = dates > last - pd.Timedelta(days=cfg.signal_smoothing * 3)
    pred = pd.Series(X[recent].values @ coef + b0, index=X.index[recent])
    sig = smooth_signal(pred, cfg).loc[last]

    r = p["close"].pct_change(fill_method=None)
    vol = r.rolling(20, min_periods=10).std().loc[last]
    adv = p["quote_volume"].rolling(20, min_periods=10).mean().loc[last]
    w = signal_to_weights(sig, adv, vol, cfg, shortable=p["shortable"].loc[last])
    if cfg.beta_hedge != "none":
        from cq.portfolio import apply_beta_hedge
        tg = apply_beta_hedge(w.reindex(p["close"].columns).fillna(0.0).to_frame(last).T, p, cfg)
        print(f"BTC 對沖：組合對 BTC beta {tg.attrs['port_beta_pre_hedge'].iloc[0]:+.3f} → {cfg.hedge_symbol} 加 "
              f"{tg.loc[last, cfg.hedge_symbol] - w.get(cfg.hedge_symbol, 0.0):+.4f}")
        w = tg.loc[last]
    w = w[w != 0].sort_values(ascending=False)
    print(f"\n=== 訊號日 {last.date()} | alpha={alpha:g} ===")
    print(pd.DataFrame({"weight": w, "signal_z": sig.reindex(w.index)}).round(4).to_string())
    print(f"多頭 {w[w > 0].sum():.2f}  空頭 {-w[w < 0].sum():.2f}  淨 {w.sum():.2f}")

    execute_targets(w, p, last, cfg, execute, live)


def execute_targets(w: pd.Series, p: dict, last, c: Config, execute: bool, live: bool):
    """目標權重 → 風控 → 計畫 → 分批限價執行。不加 --execute 時用模擬交易所完整跑一遍（dry-run）。"""
    from cq import execution as ex
    from cq.exchange import SimExchange, SymbolRules, BinancePerp, BinanceSpot
    hedge = c.hedge_symbol if c.beta_hedge != "none" else None
    w = w[w.abs() > 1e-9]
    if not execute:
        px = p["close"].loc[last]
        perp_ok = p["shortable"].loc[last] if "shortable" in p else p["close"].loc[last].notna()
        hs = c.half_spread_bps / 1e4
        quotes = {s: (float(px[s]) * (1 - hs), float(px[s]) * (1 + hs)) for s in w.index}
        rules = {s: SymbolRules(float(px[s]) * 1e-5, 1e-6, 1e-6, 5.0) for s in w.index}
        on_perp = {s for s in w.index if bool(perp_ok.get(s, False)) or s == hedge}
        apis = {"perp": SimExchange(quotes=quotes, sym_rules={s: rules[s] for s in on_perp}, cash=c.capital),
                "spot": SimExchange(quotes=quotes, sym_rules={s: rules[s] for s in w.index if s not in on_perp},
                                    venue="spot", cash=0.0)}
        try:
            df = ex.rebalance(w, apis, hedge, sleep=lambda s: None, state_path="live_dryrun/state.json",
                              log_path=None, lim=ex.limits_from_rules(c.lockbox_dir, kill_file="live_dryrun/KILL"))
        except ex.RiskError as e:
            raise SystemExit(f"風控拒絕：{e}")
        print("\n[DRY-RUN：模擬交易所，未送出任何訂單]")
    else:
        apis = {"perp": BinancePerp(live=live), "spot": BinanceSpot(live=live)}
        perp_syms = [s for s in w.index if s in apis["perp"].rules()]
        apis["perp"].prepare(perp_syms, leverage=2)
        try:
            df = ex.rebalance(w, apis, hedge, lim=ex.limits_from_rules(c.lockbox_dir))
        except ex.RiskError as e:
            raise SystemExit(f"風控拒絕，未送出任何訂單：{e}")
        print(f"\n[已送出至{'正式網' if live else '測試網'}；紀錄寫入 live/executions.csv]")
    if df.empty:
        print("不需要交易")
        return
    cols = ["symbol", "venue", "side", "target_w", "requested", "filled", "fill_ratio", "slippage_bps", "orders_sent", "status"]
    print(df[cols].round(4).to_string(index=False))


def emergency_flatten(live: bool):
    from cq import execution as ex
    from cq.exchange import BinancePerp, BinanceSpot
    apis = {"perp": BinancePerp(live=live), "spot": BinanceSpot(live=live)}
    ex.trip_kill(ex.RiskLimits(), "手動緊急平倉（--flatten）")
    print(ex.flatten(apis).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["backtest", "signal", "robust", "bias", "diagnose", "turnover", "hedge", "register", "lockbox", "paper", "health", "snapshot", "costs", "watchdog"])
    ap.add_argument("--source", default=None, choices=["binance_archive", "binance", "synthetic"],
                    help="預設：回測類用 binance_archive，signal 用 binance（REST 即時）")
    ap.add_argument("--universe-mode", default=None, choices=["pit", "survivor"])
    ap.add_argument("--max-symbols", type=int, default=None, help="archive 只抓前 N 個幣（除錯用）")
    ap.add_argument("--start", default=None)
    ap.add_argument("--n-symbols", type=int, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="覆寫任一 Config 參數，可重複，例如 --set horizon=10 --set portfolio_method=optimizer")
    ap.add_argument("--registered", action="store_true", help="signal：改用 lockbox/registration.json 登記的候選設定（紙上交易用）")
    ap.add_argument("--target", default="paper", choices=["paper", "costdata"], help="watchdog：要檢查哪個排程")
    ap.add_argument("--force", action="store_true", help="register：覆寫既有登記；lockbox：未滿最低天數也打開")
    ap.add_argument("--execute", action="store_true", help="真的送單（預設測試網）")
    ap.add_argument("--live", action="store_true", help="使用正式網（危險；另需環境變數 CQ_LIVE_CONFIRM=yes）")
    ap.add_argument("--flatten", action="store_true", help="signal：緊急全部平倉並建立 live/KILL 停機檔")
    a = ap.parse_args()
    cfg = Config(source=a.source or ("binance" if a.mode == "signal" else "binance_archive"))
    if a.universe_mode: cfg.universe_mode = a.universe_mode
    if a.max_symbols: cfg.archive_max_symbols = a.max_symbols
    for kv in a.set:
        k, v = kv.split("=", 1)
        if not hasattr(cfg, k):
            ap.error(f"未知參數 {k}")
        cur = getattr(cfg, k)
        if isinstance(cur, bool):
            v = v.lower() in ("1", "true", "yes")
        elif isinstance(cur, (int, float)) and not isinstance(cur, bool):
            v = type(cur)(float(v)) if isinstance(cur, int) else float(v)
        setattr(cfg, k, v)
    if a.start: cfg.start = a.start
    if a.n_symbols: cfg.n_symbols = a.n_symbols
    if a.out: cfg.out_dir = a.out
    setup(cfg)
    if a.mode == "backtest":
        backtest(cfg)
    elif a.mode == "watchdog":
        raise SystemExit(monitor.watchdog(a.target))
    elif a.mode == "snapshot":
        logs = costdata.snapshot(cfg)
        raise SystemExit(0 if any(x["rows"] for x in logs) else 1)
    elif a.mode == "costs":
        costdata.analyze(cfg)
    elif a.mode == "health":
        raise SystemExit(monitor.report())
    elif a.mode == "paper":
        paper.run(cfg.lockbox_dir)
    elif a.mode == "register":
        lockbox.register(cfg, force=a.force)
    elif a.mode == "lockbox":
        lockbox.open_lockbox(cfg, force=a.force)
    elif a.mode == "hedge":
        turnover.run_hedge(cfg)
    elif a.mode == "turnover":
        turnover.run(cfg)
    elif a.mode == "diagnose":
        diagnostics.run(cfg)
    elif a.mode == "bias":
        survivorship_bias(cfg)
    elif a.mode == "robust":
        robustness.run(cfg)
    elif a.flatten:
        emergency_flatten(a.live)
    elif a.registered:
        registered_signal(cfg.lockbox_dir, a.execute, a.live)
    else:
        live_signal(cfg, a.execute, a.live)


if __name__ == "__main__":
    main()
