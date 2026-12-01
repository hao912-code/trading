"""事先寫定的決策規則：每個分支都要有確定的結果。"""
import os

import pandas as pd
import pytest

from cq.decision import load_rules, lockbox_decision, stage_review, live_stop_check
from cq.exchange import SimExchange, SymbolRules
from cq.execution import rebalance, limits_from_rules, RiskLimits

RULES, _ = load_rules("lockbox")
ALL_OK = {"a": True, "b": True, "c": True, "d": True}


def test_rules_file_is_consistent_with_registration():
    import json
    reg = json.load(open("lockbox/registration.json"))
    assert RULES["candidate"] == reg["candidate"]
    assert RULES["stops"]["is_max_drawdown"] == pytest.approx(reg["is_stats"]["最大回撤"], abs=1e-3)
    assert RULES["stops"]["stop_drawdown"] == pytest.approx(1.5 * reg["is_stats"]["最大回撤"], abs=2e-3)
    assert not RULES["change_control"]["rules_change_after_lockbox_opened_allowed"]


@pytest.mark.parametrize("stats,checks,expect,frac", [
    ({"淨Sharpe": 1.3, "平均IC": 0.12}, ALL_OK, "上線試行", 0.10),
    ({"淨Sharpe": 0.4, "平均IC": 0.12}, ALL_OK, "上線試行", 0.05),
    ({"淨Sharpe": 0.4, "平均IC": 0.02}, {**ALL_OK, "IC": False}, "訊號失效", 0.0),
    ({"淨Sharpe": -0.2, "平均IC": 0.12}, {**ALL_OK, "SR": False}, "無法變現", 0.0),
    ({"淨Sharpe": 0.8, "平均IC": 0.12}, {**ALL_OK, "換手": False}, "換手或回撤", 0.0),
    ({"淨Sharpe": 0.8, "平均IC": float("nan")}, {**ALL_OK, "IC": False}, "訊號失效", 0.0),
])
def test_lockbox_branches(stats, checks, expect, frac):
    d = lockbox_decision(stats, checks, RULES)
    assert expect in d["decision"] and d["capital_frac"] == frac and d["next_steps"]


GOOD = dict(live_net_sharpe=0.8, realized_cost_vs_model=1.1, tracking_corr=0.85, tracking_diff_annual=-0.03,
            fill_ratio=0.98, unexplained_kills=0)


def test_stage_promote_hold_demote_stop():
    assert stage_review(1, GOOD, RULES)["stage"] == 2
    assert stage_review(4, GOOD, RULES)["stage"] == 4
    bad = {**GOOD, "realized_cost_vs_model": 2.0}
    assert stage_review(2, bad, RULES)["action"].startswith("維持")
    assert stage_review(2, bad, RULES, prior_holds=1)["stage"] == 1
    assert stage_review(1, bad, RULES, prior_holds=1)["action"] == "停止實盤"


def test_live_stops():
    assert live_stop_check(-0.10, 0.05, [0.99] * 3, RULES) == []
    assert live_stop_check(-0.25, 0.05, [], RULES)[0]["action"] == "降一級"
    assert live_stop_check(-0.40, 0.05, [], RULES)[0]["action"] == "停機"
    assert any(a["action"] == "停機" for a in live_stop_check(0.0, -0.01, [], RULES))
    assert live_stop_check(0.0, None, [0.7, 0.75, 0.6], RULES)[0]["action"] == "暫停"
    assert live_stop_check(0.0, None, [0.7, 0.9, 0.6], RULES) == []


def test_execution_limits_follow_rules():
    lim = limits_from_rules("lockbox")
    assert lim.drawdown_stop == RULES["stops"]["stop_drawdown"]
    assert lim.daily_loss_limit == RULES["stops"]["daily_loss_limit"]


def test_drawdown_stop_flattens(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    ex = SimExchange(quotes={"ETHUSDT": (2999.0, 3001.0)}, sym_rules={"ETHUSDT": SymbolRules(0.01, 0.01, 0.01, 5)})
    lim = RiskLimits(daily_loss_limit=-0.99)            # 隔離：只測回撤停機
    rebalance(pd.Series({"ETHUSDT": 0.1}), {"perp": ex}, None, lim=lim, sleep=lambda s: None)
    ex.cash -= 400_000                                  # 權益跌 40%（分好幾天跌，不觸發單日停損）
    rebalance(pd.Series({"ETHUSDT": 0.1}), {"perp": ex}, None, lim=lim, sleep=lambda s: None)
    assert os.path.exists("live/KILL")
    assert all(abs(q) < ex.sym_rules[s].step for s, q in ex.positions().items())
