"""事先寫定的決策規則（lockbox/decision_rules.json）→ 機械化的決定。

  lockbox_decision()   鎖箱打開時：上線與否、初始資金比例、未通過時的原因分類與下一步
  stage_review()       實盤每個階段結束時：升級 / 維持 / 降級
  live_stop_check()    實盤每天：回撤、訊號 IC、成交率 → 停機 / 降級 / 暫停
規則本身在鎖箱打開前寫定並 commit；打開後不得修改（rules_change_after_lockbox_opened_allowed=false）。
"""
from __future__ import annotations

import hashlib
import json
import os


def load_rules(lockbox_dir: str = "lockbox") -> tuple[dict, str]:
    path = os.path.join(lockbox_dir, "decision_rules.json")
    raw = open(path, "rb").read()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()[:16]


def lockbox_decision(stats: dict, checks: dict[str, bool], rules: dict) -> dict:
    d = rules["lockbox_decision"]
    if not all(checks.values()):
        failed = [k for k, ok in checks.items() if not ok]
        ic = stats.get("平均IC")
        if ic is None or not (ic > d["signal_failed_if_mean_ic_below"]):
            return {"decision": "不上線：訊號失效", "capital_frac": 0.0, "failed": failed,
                    "next_steps": ["淘汰此候選，不再調整它的參數",
                                   "鎖箱期數據之後可以當研究數據，但任何新版本都要重新登記、另開新的鎖箱期"]}
        if not (stats["淨Sharpe"] > 0):
            return {"decision": "不上線：訊號仍在但無法變現", "capital_frac": 0.0, "failed": failed,
                    "next_steps": ["比對 costdata/ 的實測成本與回測成本模型（python main.py costs）",
                                   "若問題在成本或組合建構，改版成 v2 重新登記、另開新的鎖箱期；不可直接改參數上線"]}
        return {"decision": "不上線：換手或回撤超出預期", "capital_frac": 0.0, "failed": failed,
                "next_steps": ["檢查是市況異常還是策略行為改變（換手、曝險、持倉數）",
                               "任何修改都要改版成 v2 重新登記、另開新的鎖箱期"]}
    strong = stats["淨Sharpe"] >= d["strong_pass_sharpe"]
    frac = d["strong_pass_capital_frac"] if strong else d["weak_pass_capital_frac"]
    return {"decision": f"上線試行：第 1 階段，投入計畫資金的 {frac:.0%}", "capital_frac": frac, "failed": [],
            "strength": "強" if strong else "弱",
            "next_steps": [f"以計畫資金 C 的 {frac:.0%} 實盤，至少 {rules['live_stages'][0]['min_days']} 天",
                           "每天比對實盤與紙上交易（追蹤誤差、相關性）、實際成本與成交率",
                           "階段結束時依 promotion 規則決定升級、維持或降級"]}


def stage_review(stage: int, m: dict, rules: dict, prior_holds: int = 0) -> dict:
    """m：live_net_sharpe、realized_cost_vs_model、tracking_corr、tracking_diff_annual、fill_ratio、unexplained_kills。"""
    p = rules["promotion"]
    checks = {
        f"實盤淨 Sharpe > {p['live_net_sharpe_gt']}": m["live_net_sharpe"] > p["live_net_sharpe_gt"],
        f"實際成本 / 模型 ≤ {p['realized_cost_vs_model_max']}": m["realized_cost_vs_model"] <= p["realized_cost_vs_model_max"],
        f"與紙上交易日報酬相關 ≥ {p['tracking_corr_vs_paper_min']}": m["tracking_corr"] >= p["tracking_corr_vs_paper_min"],
        f"年化追蹤差 ≥ {p['tracking_diff_annual_min']:.0%}": m["tracking_diff_annual"] >= p["tracking_diff_annual_min"],
        f"成交率 ≥ {p['fill_ratio_min']:.0%}": m["fill_ratio"] >= p["fill_ratio_min"],
        "無原因不明的停機": m["unexplained_kills"] <= p["unexplained_kill_events_max"],
    }
    stages = {s["stage"]: s for s in rules["live_stages"]}
    if all(checks.values()):
        nxt = min(stage + 1, max(stages))
        return {"action": "升級" if nxt > stage else "維持（已是最高階段）", "stage": nxt,
                "capital_frac": stages[nxt]["capital_frac"], "checks": checks}
    if prior_holds >= 1:
        prv = max(stage - 1, 0)
        return {"action": "降級" if prv else "停止實盤", "stage": prv,
                "capital_frac": stages[prv]["capital_frac"] if prv else 0.0, "checks": checks}
    return {"action": "維持（再觀察 90 天）", "stage": stage, "capital_frac": stages[stage]["capital_frac"],
            "checks": checks}


def live_stop_check(drawdown: float, rolling_ic: float | None, recent_fill_ratios: list[float], rules: dict) -> list[dict]:
    s = rules["stops"]
    acts = []
    if drawdown <= s["stop_drawdown"]:
        acts.append({"action": "停機", "reason": f"回撤 {drawdown:.1%} 超過 {s['stop_drawdown']:.1%}（IS 最大回撤的 1.5 倍）"})
    elif drawdown <= s["demote_drawdown"]:
        acts.append({"action": "降一級", "reason": f"回撤 {drawdown:.1%} 超過 IS 最大回撤 {s['demote_drawdown']:.1%}"})
    if rolling_ic is not None and rolling_ic < s["rolling_ic_stop_below"]:
        acts.append({"action": "停機", "reason": f"近 {s['rolling_ic_days']} 日訊號 IC {rolling_ic:.3f} < {s['rolling_ic_stop_below']}"})
    k = s["fill_ratio_pause_consecutive"]
    if len(recent_fill_ratios) >= k and all(f < s["fill_ratio_pause_below"] for f in recent_fill_ratios[-k:]):
        acts.append({"action": "暫停", "reason": f"連續 {k} 次調倉成交率 < {s['fill_ratio_pause_below']:.0%}，先查執行問題"})
    return acts
