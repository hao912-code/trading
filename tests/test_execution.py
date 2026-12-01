"""下單模組測試：全部用模擬交易所，不需網路與金鑰。"""
import math
import os

import pandas as pd
import pytest

from cq.exchange import SimExchange, SymbolRules, Order
from cq.execution import (RiskLimits, RiskError, ExecParams, Executor, check_targets, plan, rebalance,
                          round_step, round_price, flatten, check_kill)

RULES = {"BTCUSDT": SymbolRules(0.1, 0.001, 0.001, 5.0), "ETHUSDT": SymbolRules(0.01, 0.01, 0.01, 5.0),
         "SOLUSDT": SymbolRules(0.01, 0.1, 0.1, 5.0), "XUSDT": SymbolRules(0.0001, 1.0, 1.0, 5.0)}
QUOTES = {"BTCUSDT": (59990.0, 60010.0), "ETHUSDT": (2999.0, 3001.0), "SOLUSDT": (99.9, 100.1), "XUSDT": (0.999, 1.001)}
NOSLEEP = lambda s: None


def sim(venue="perp", rules=None, **kw):
    r = rules or {k: v for k, v in RULES.items() if k != "XUSDT"}
    return SimExchange(quotes=dict(QUOTES), sym_rules=r, venue=venue, **kw)


@pytest.fixture
def tmp_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return tmp_path


# ---------- 取整 ----------
def test_round_step_toward_zero():
    assert round_step(1.23456, 0.01) == 1.23 and round_step(-1.239, 0.01) == -1.23
    assert round_step(0.3, 0.1) == pytest.approx(0.3)       # 浮點誤差不應多扣一格


def test_round_price_direction():
    assert round_price(100.057, 0.01, "BUY") == 100.05
    assert round_price(100.051, 0.01, "SELL") == 100.06


# ---------- 風控 ----------
def test_risk_rejects_bad_targets():
    lim = RiskLimits()
    ok = pd.Series({"ETHUSDT": 0.15, "SOLUSDT": -0.1, "BTCUSDT": -0.4})
    check_targets(ok, "BTCUSDT", lim)
    for bad in (pd.Series({"ETHUSDT": 0.3}), pd.Series({"ETHUSDT": float("nan")}),
                pd.Series({"ETHUSDT": 0.15, "BTCUSDT": -2.0}),
                pd.Series({f"S{i}": 0.15 for i in range(8)})):
        with pytest.raises(RiskError):
            check_targets(bad, "BTCUSDT", lim)


def test_risk_turnover_limit():
    with pytest.raises(RiskError, match="換手"):
        check_targets(pd.Series({"ETHUSDT": 0.15, "SOLUSDT": -0.15}), None, RiskLimits(max_turnover=0.2),
                      current_w=pd.Series({"ETHUSDT": -0.15, "SOLUSDT": 0.15}))


def test_turnover_not_checked_from_flat():
    check_targets(pd.Series({"ETHUSDT": 0.15, "SOLUSDT": -0.15}), None, RiskLimits(max_turnover=0.2),
                  current_w=pd.Series(dtype=float))


def test_spot_cannot_short():
    apis = {"spot": sim("spot", rules={"XUSDT": RULES["XUSDT"]})}
    with pytest.raises(RiskError, match="不能放空"):
        plan(pd.Series({"XUSDT": -0.05}), apis, {"XUSDT": "spot"}, 1e6, RiskLimits())


def test_order_size_cap():
    apis = {"perp": sim()}
    with pytest.raises(RiskError, match="單筆"):
        plan(pd.Series({"ETHUSDT": 0.15}), apis, {"ETHUSDT": "perp"}, 1e6, RiskLimits(max_order_frac=0.1))
    # 對沖部位用 max_hedge 上限，不受一般單筆上限限制
    plan(pd.Series({"BTCUSDT": -0.6}), apis, {"BTCUSDT": "perp"}, 1e6, RiskLimits(max_order_frac=0.1), "BTCUSDT")


# ---------- 計畫 ----------
def test_plan_quantities_and_skips():
    ex = sim()
    ex.pos = {"SOLUSDT": -500.0, "BTCUSDT": 1.0}
    it = {i.symbol: i for i in plan(pd.Series({"ETHUSDT": 0.12, "SOLUSDT": -0.03, "BTCUSDT": 0.0601}),
                                     {"perp": ex}, {s: "perp" for s in RULES}, 1e6, RiskLimits())}
    assert it["ETHUSDT"].side == "BUY" and it["ETHUSDT"].qty == pytest.approx(40.0)          # 0.12*1e6/3000
    assert it["SOLUSDT"].side == "BUY" and it["SOLUSDT"].qty == pytest.approx(200) and it["SOLUSDT"].reduce_only  # -500 → -300 張
    assert "BTCUSDT" not in it                                                                # 調整 0.0001 張 < 最小交易額 → 略過


def test_plan_closes_positions_not_in_targets_and_sells_first():
    ex = sim()
    ex.pos = {"SOLUSDT": 300.0}
    ints = plan(pd.Series({"ETHUSDT": 0.05}), {"perp": ex}, {s: "perp" for s in RULES}, 1e6, RiskLimits())
    assert [i.symbol for i in ints] == ["SOLUSDT", "ETHUSDT"]
    assert ints[0].side == "SELL" and ints[0].qty == 300 and ints[0].reduce_only


# ---------- 執行 ----------
def test_passive_fills_and_never_market():
    ex = sim(passive_fill=0.6)
    it = plan(pd.Series({"ETHUSDT": 0.1}), {"perp": ex}, {"ETHUSDT": "perp"}, 1e6, RiskLimits())
    out = Executor({"perp": ex}, ExecParams(slices=3, chase=1), sleep=NOSLEEP).execute(it)
    assert out[0].status == "FILLED"
    assert ex.pos["ETHUSDT"] == pytest.approx(33.33, abs=0.01)
    assert all(o.type == "LIMIT" for o in ex.orders.values())
    # 被動成交在買一（2999），平均成本低於賣一
    assert out[0].cost_quote / out[0].filled < 3001


def test_ioc_price_cap_and_partial_report(tmp_cwd):
    ex = sim(passive_fill=0.0, depth=10.0)             # 被動單永遠不成交、簿子只有 10 張
    it = plan(pd.Series({"ETHUSDT": 0.1}), {"perp": ex}, {"ETHUSDT": "perp"}, 1e6, RiskLimits())
    out = Executor({"perp": ex}, ExecParams(slices=2, chase=0, max_slip_bps=20), sleep=NOSLEEP).execute(it)
    ioc = [o for o in ex.orders.values() if o.tif == "IOC"]
    assert len(ioc) == 1 and ioc[0].price <= 3001 * 1.002
    assert out[0].status == "PARTIAL" and out[0].filled == pytest.approx(10.0)


def test_idempotent_retry_after_network_error():
    ex = sim(fail_next=1)                               # 第一次送單其實成功，但回應遺失
    it = plan(pd.Series({"ETHUSDT": 0.1}), {"perp": ex}, {"ETHUSDT": "perp"}, 1e6, RiskLimits())
    Executor({"perp": ex}, ExecParams(slices=1), sleep=NOSLEEP).execute(it)
    assert ex.n_place == 1                              # 查到已送出，沒有重送
    assert ex.pos["ETHUSDT"] == pytest.approx(33.33, abs=0.01)


def test_spot_and_perp_routing(tmp_cwd):
    perp, spot = sim(), sim("spot", rules={"XUSDT": RULES["XUSDT"]}, cash=0.0)
    w = pd.Series({"ETHUSDT": 0.1, "XUSDT": 0.05, "BTCUSDT": -0.1})
    df = rebalance(w, {"perp": perp, "spot": spot}, "BTCUSDT", params=ExecParams(slices=2), sleep=NOSLEEP)
    assert set(df.loc[df.venue == "spot", "symbol"]) == {"XUSDT"}
    assert spot.pos["XUSDT"] > 0 and perp.pos["BTCUSDT"] < 0
    assert os.path.exists("live/executions.csv")


def test_daily_loss_trips_kill_and_flattens(tmp_cwd):
    ex = sim()
    ex.pos = {"ETHUSDT": 30.0}
    rebalance(pd.Series({"ETHUSDT": 0.09}), {"perp": ex}, None, sleep=NOSLEEP)     # 記錄當日起始權益
    ex.quotes["ETHUSDT"] = (1499.0, 1501.0)            # 暴跌 50%
    ex.cash -= 100_000
    rebalance(pd.Series({"ETHUSDT": 0.09}), {"perp": ex}, None, sleep=NOSLEEP)
    assert os.path.exists("live/KILL")
    assert abs(ex.positions().get("ETHUSDT", 0)) < 0.01
    with pytest.raises(RiskError, match="停機"):
        check_kill(RiskLimits())


def test_client_ids_unique_across_executors():
    ids = {Executor({}, sleep=NOSLEEP)._cid() for _ in range(5000)}
    assert len(ids) == 5000 and all(len(i) <= 36 for i in ids)


def test_flatten_all():
    perp, spot = sim(), sim("spot", rules={"XUSDT": RULES["XUSDT"]})
    perp.pos, spot.pos = {"ETHUSDT": -10.0, "SOLUSDT": 50.0}, {"XUSDT": 1000.0}
    flatten({"perp": perp, "spot": spot}, sleep=NOSLEEP)
    assert not perp.positions() and not spot.positions()
