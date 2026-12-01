"""候選策略登記與鎖箱期（lock-box）。

流程
  1. register：在事先宣告的小網格中，只用 IS 淨 Sharpe 選出候選 → 凍結完整設定、程式碼雜湊、成功標準
     → 寫入 lockbox/registration.json（請 commit，git 歷史即為防竄改紀錄）
  2. 之後所有研究模式（backtest / robust / …）都看不到 lockbox_start 之後的數據
  3. lockbox：累積滿 lockbox_min_days 天後，以「登記時的設定」跑一次，只評估鎖箱期；每次打開都記錄在 openings.json

為什麼鎖箱期從「未來」開始：2025-01 之後的 OOS 已被反覆查看，歷史上沒有乾淨未看過的區段可用。
"""
from __future__ import annotations

import glob
import hashlib
import json
import logging
import os
from dataclasses import replace, asdict
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from .config import Config
from .data import load_data
from .factors import build_dataset
from .pipeline import run_strategy, default_is_end
from .portfolio import smooth_signal, build_targets
from .backtest import run_backtest
from .robustness import probabilistic_sharpe, deflated_sharpe, block_bootstrap, bootstrap_summary

log = logging.getLogger(__name__)
ANN = 365

# ---- 事先宣告的候選網格（H=20 低頻）：只在這 6 個裡面、只用 IS 選 ----
CANDIDATE_NAME = "h20_lowfreq"
CANDIDATE_BASE = dict(horizon=20, signal_smoothing=5, beta_hedge="btc")
CANDIDATE_GRID = [
    dict(rebalance_every=reb, portfolio_method=pm, **({"tc_mult": 2.0} if pm == "optimizer" else {}))
    for reb in (5, 10, 20) for pm in ("rank", "optimizer")
]

# ---- 事先定好的成功標準（鎖箱期必須全部通過） ----
CRITERIA = {
    "net_sharpe_gt": 0.0,          # 鎖箱期淨 Sharpe > 0
    "mean_ic_gt": 0.05,            # 鎖箱期平均 rank IC > 0.05
    "turnover_max_mult": 1.5,      # 年化換手 ≤ IS 的 1.5 倍
    "maxdd_max_mult": 1.5,         # 最大回撤 ≤ IS 最大回撤的 1.5 倍
}


STRATEGY_MODULES = ["config", "data", "archive", "factors", "model", "portfolio", "backtest", "pipeline"]


def code_hash(root: str = ".") -> str:
    """只雜湊會影響策略結果的模組（數據、因子、模型、組合、回測）；報告、記錄、診斷類程式不計入。"""
    h = hashlib.sha256()
    for f in [os.path.join(root, "cq", f"{m}.py") for m in STRATEGY_MODULES]:
        h.update(os.path.basename(f).encode())
        h.update(open(f, "rb").read())
    return h.hexdigest()[:16]


def config_hash(c: Config) -> str:
    return hashlib.sha256(json.dumps(asdict(c), sort_keys=True, default=str).encode()).hexdigest()[:16]


def _stats(b: pd.DataFrame, ic: pd.Series) -> dict:
    n = b["net_ret"]
    nav = (1 + n).cumprod()
    yrs = len(b) / ANN
    return {"淨Sharpe": n.mean() / n.std() * np.sqrt(ANN), "毛Sharpe": b["gross_ret"].mean() / b["gross_ret"].std() * np.sqrt(ANN),
            "年化淨報酬": n.mean() * ANN, "最大回撤": (nav / nav.cummax() - 1).min(),
            "年化換手": b["turnover"].sum() / yrs / 2, "年化成本": -b["cost"].sum() / yrs,
            "平均IC": ic.reindex(b.index).mean(), "天數": len(b)}


# =====================================================================
# 1. 登記
# =====================================================================
def register(cfg: Config, force: bool = False):
    os.makedirs(cfg.lockbox_dir, exist_ok=True)
    path = os.path.join(cfg.lockbox_dir, "registration.json")
    if os.path.exists(path) and not force:
        raise SystemExit(f"{path} 已存在。重新登記會讓先前的鎖箱期作廢；確定要做請加 --force。")

    p, uni = load_data(cfg)                           # 研究模式：看不到鎖箱期
    # IS 切點沿用主設定（H=3）的切點，與先前所有報告一致
    is_end = default_is_end(build_dataset(p, uni, cfg)[0], cfg)
    c0 = replace(cfg, **CANDIDATE_BASE)
    res = run_strategy(c0, p, uni, is_end=is_end)     # H=20：因子篩選與 α 都只用 IS
    rows, cfgs = {}, {}
    for kw in CANDIDATE_GRID:
        c = replace(c0, **kw)
        bt = run_backtest(build_targets(smooth_signal(res["pred"], c), p, c, ic=res["ic"]), p, c)
        name = f"每{kw['rebalance_every']}日 {kw['portfolio_method']}" + (f"×{kw['tc_mult']:g}" if "tc_mult" in kw else "")
        si = _stats(bt[bt.index <= is_end], res["ic"])
        so = _stats(bt[bt.index > is_end], res["ic"])
        rows[name] = {**{f"IS {k}": v for k, v in si.items()}, **{f"已看過OOS {k}": v for k, v in so.items()}}
        cfgs[name] = (c, si)
        log.info("  %-22s IS Sharpe %5.2f | (已看過 OOS %5.2f)", name, si["淨Sharpe"], so["淨Sharpe"])
    tab = pd.DataFrame(rows).T
    best = tab["IS 淨Sharpe"].idxmax()                # ← 唯一的選擇規則
    c_best, is_stats = cfgs[best]

    # 凍結：alpha 與因子清單也一起凍結，日後打開鎖箱時不重選
    lock_start = cfg.lockbox_start or (p["close"].index[-1] + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    c_frozen = replace(c_best, lockbox_start=lock_start)
    reg = {
        "candidate": CANDIDATE_NAME, "variant": best,
        "registered_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data_last_date": str(p["close"].index[-1].date()), "lockbox_start": lock_start,
        "lockbox_min_days": cfg.lockbox_min_days, "is_end": str(is_end.date()),
        "selection_rule": "IS 淨 Sharpe 最高者（事先宣告的 6 組網格）；已看過的 OOS 不參與選擇",
        "grid": [dict(CANDIDATE_BASE, **g) for g in CANDIDATE_GRID],
        "frozen_alpha": res["alpha"], "frozen_factors": res["factors"],
        "is_stats": is_stats, "criteria": CRITERIA,
        "n_trials_total": len(CANDIDATE_GRID) + len(cfg.alphas) - 1 + 17 + cfg.n_trials_extra,
        "config": asdict(c_frozen), "config_hash": config_hash(c_frozen), "code_hash": code_hash(),
    }
    with open(path, "w") as fh:
        json.dump(reg, fh, ensure_ascii=False, indent=2, default=float)

    d = tab.copy()
    for col in d.columns:
        if any(x in col for x in ("報酬", "回撤", "成本")):
            d[col] = d[col].map(lambda v: f"{v:.1%}")
        elif "換手" in col:
            d[col] = d[col].map(lambda v: f"{v:.1f}x")
        elif "天數" in col:
            d[col] = d[col].map(lambda v: f"{int(v)}")
        else:
            d[col] = d[col].map(lambda v: f"{v:.3f}" if "IC" in col else f"{v:.2f}")
    d.index = [f"**{i}** ⬅ 登記" if i == best else i for i in d.index]
    is_cols = [c for c in d.columns if c.startswith("IS")]
    oos_cols = [c for c in d.columns if c.startswith("已看過")]
    md = f"""# 候選登記：{CANDIDATE_NAME}

- 登記時間（UTC）：{reg['registered_at_utc']}；數據最後一日 {reg['data_last_date']}
- **鎖箱期起點：{lock_start}**（之後的數據所有研究模式都看不到）；至少累積 {cfg.lockbox_min_days} 天才可打開
- 共同設定：H=20、訊號平滑 5 日、BTC 永續對沖；IS 截止 {is_end.date()}；因子 {len(res['factors'])} 個、α={res['alpha']:g}（皆只用 IS 選出並凍結）
- 選擇規則：{reg['selection_rule']} → **{best}**
- 設定雜湊 `{reg['config_hash']}`、程式碼雜湊 `{reg['code_hash']}`；累計試驗次數 N = {reg['n_trials_total']}

## IS（選擇依據）
{d[is_cols].to_markdown()}

## 已看過的 OOS（2025-01 起，僅供參考，不參與選擇、不算驗證）
{d[oos_cols].to_markdown()}

## 鎖箱期成功標準（事先寫定，必須全部通過）
- 淨 Sharpe > {CRITERIA['net_sharpe_gt']}
- 平均 rank IC > {CRITERIA['mean_ic_gt']}
- 年化換手 ≤ IS 的 {CRITERIA['turnover_max_mult']} 倍（IS：{is_stats['年化換手']:.1f}x）
- 最大回撤 ≤ IS 最大回撤的 {CRITERIA['maxdd_max_mult']} 倍（IS：{is_stats['最大回撤']:.1%}）
"""
    with open(os.path.join(cfg.lockbox_dir, "registration.md"), "w") as fh:
        fh.write(md)
    print(md)
    return reg


def approved_code_hashes(lockbox_dir: str, reg: dict) -> dict[str, str]:
    """登記時的程式碼雜湊 + amendments.json 中記錄過的修正版本 → {hash: 說明}。"""
    out = {reg["code_hash"]: "登記時版本"}
    path = os.path.join(lockbox_dir, "amendments.json")
    if os.path.exists(path):
        for a in json.load(open(path)):
            out[a["code_hash"]] = f"{a['date']} 修正：{a['title']}"
    return out


def load_registered(lockbox_dir: str) -> tuple[dict, Config]:
    """讀取登記檔並重建凍結的 Config；設定雜湊不符則拒絕。"""
    path = os.path.join(lockbox_dir, "registration.json")
    if not os.path.exists(path):
        raise SystemExit("尚未登記候選，請先執行 python main.py register")
    reg = json.load(open(path))
    c = Config(**{**reg["config"], "alphas": tuple(reg["config"]["alphas"])})
    if config_hash(c) != reg["config_hash"]:
        raise SystemExit("設定雜湊不符：registration.json 可能被修改過")
    return reg, c


# =====================================================================
# 2. 打開鎖箱
# =====================================================================
def open_lockbox(cfg: Config, force: bool = False):
    path = os.path.join(cfg.lockbox_dir, "registration.json")
    if not os.path.exists(path):
        raise SystemExit("尚未登記候選，請先執行 python main.py register")
    reg = json.load(open(path))
    c = Config(**{**reg["config"], "alphas": tuple(reg["config"]["alphas"])})   # 一律用登記時的設定，忽略命令列覆寫
    if config_hash(c) != reg["config_hash"]:
        raise SystemExit("設定雜湊不符：registration.json 可能被修改過")
    code_now = code_hash()
    approved = approved_code_hashes(cfg.lockbox_dir, reg)
    if code_now not in approved:
        log.warning("程式碼雜湊 %s 不在登記或修正紀錄中（lockbox/amendments.json）。結果不可信，請先記錄修正內容。", code_now)
    elif code_now != reg["code_hash"]:
        log.warning("程式碼與登記時不同，但屬於已記錄的修正：%s", approved[code_now])

    p, uni = load_data(c, allow_lockbox=True)
    start = pd.Timestamp(reg["lockbox_start"])
    days = int((p["close"].index >= start).sum())
    if days < c.lockbox_min_days and not force:
        raise SystemExit(f"鎖箱期目前只有 {days} 天，需滿 {c.lockbox_min_days} 天。現在打開會浪費這段樣本；確定請加 --force。")

    log_path = os.path.join(c.lockbox_dir, "openings.json")
    openings = json.load(open(log_path)) if os.path.exists(log_path) else []
    if openings:
        log.warning("鎖箱期已被打開過 %d 次；之後的結果不再是乾淨的樣本外。", len(openings))

    res = run_strategy(c, p, uni, alpha=reg["frozen_alpha"], is_end=pd.Timestamp(reg["is_end"]),
                       factors=reg["frozen_factors"])
    bt, ic = res["bt"], res["ic"]
    lb = bt[bt.index >= start]
    if len(lb) < 5:
        raise SystemExit(f"鎖箱期內可評估的天數不足（{len(lb)} 天）")
    st = _stats(lb, ic)
    is_st = reg["is_stats"]
    crit = reg["criteria"]
    checks = {
        f"淨 Sharpe > {crit['net_sharpe_gt']}": st["淨Sharpe"] > crit["net_sharpe_gt"],
        f"平均 IC > {crit['mean_ic_gt']}": (st["平均IC"] or -1) > crit["mean_ic_gt"],
        f"換手 ≤ IS×{crit['turnover_max_mult']}": st["年化換手"] <= is_st["年化換手"] * crit["turnover_max_mult"],
        f"最大回撤 ≤ IS×{crit['maxdd_max_mult']}": st["最大回撤"] >= is_st["最大回撤"] * crit["maxdd_max_mult"],
    }
    boot = bootstrap_summary(block_bootstrap(lb["net_ret"]))
    dsr = deflated_sharpe(lb["net_ret"], var_sr_daily=(0.5 / np.sqrt(ANN)) ** 2, n_trials=reg["n_trials_total"])
    passed = all(checks.values())
    from .decision import load_rules, lockbox_decision
    rules, rules_hash = load_rules(c.lockbox_dir)
    dec = lockbox_decision(st, checks, rules)
    openings.append({"opened_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                     "lockbox_days": len(lb), "passed": passed, "code_hash": code_now,
                     "decision": dec["decision"], "rules_hash": rules_hash,
                     "stats": st, "forced": bool(force)})
    with open(log_path, "w") as fh:
        json.dump(openings, fh, ensure_ascii=False, indent=2, default=float)

    lines = "\n".join(f"- {'✓' if ok else '✗'} {k}" for k, ok in checks.items())
    md = f"""# 鎖箱期結果：{reg['candidate']}（{reg['variant']}）

- 鎖箱期 {start.date()} ~ {lb.index[-1].date()}（{len(lb)} 天）；第 {len(openings)} 次打開{'（強制提前打開）' if force else ''}
- 設定雜湊 `{reg['config_hash']}`；程式碼雜湊 登記時 `{reg['code_hash']}` / 現在 `{code_now}`

## 成功標準：{'**全部通過**' if passed else '**未通過**'}
{lines}

## 依事先寫定的決策規則（`decision_rules.json`，雜湊 `{rules_hash}`）
**{dec["decision"]}**

{chr(10).join("- " + x for x in dec["next_steps"])}

## 鎖箱期績效
{pd.Series(st).to_frame('鎖箱期').to_markdown(floatfmt='.4f')}

## 統計可信度
- Bootstrap 淨 Sharpe 95% 區間：{boot['Sharpe 2.5%']:.2f} ~ {boot['Sharpe 97.5%']:.2f}；P(Sharpe≤0) = {boot['P(Sharpe≤0)']:.2f}
- PSR(>0) = {probabilistic_sharpe(lb['net_ret']):.3f}；DSR（N={reg['n_trials_total']}，試驗間 Sharpe 標準差假設 0.5）= {dsr['DSR']:.3f}
"""
    with open(os.path.join(c.lockbox_dir, f"result_{len(openings)}.md"), "w") as fh:
        fh.write(md)
    print(md)
