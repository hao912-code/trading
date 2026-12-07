"""期貨回測引擎：手算對帳、前視檢查、換月成本、反手拆帳。"""
import numpy as np
import pandas as pd
import pytest

from futures.engine import run, metrics, size_contracts
from futures.specs import Spec

S = Spec("T", "test", "TWD", 10, 1, 10, 0.0, 0.0, 0.1, "T")      # 每點 10 元、每口單邊成本 10 元


def bars(o, c, roll=None):
    n = len(o)
    df = pd.DataFrame({"open": o, "high": np.maximum(o, c) + 1, "low": np.minimum(o, c) - 1, "close": c,
                       "raw_open": o, "raw_close": c, "roll": roll or [False] * n,
                       "date": pd.date_range("2024-01-01", periods=n, freq="D")})
    return df


def test_hand_computed_pnl():
    b = bars([100, 105, 103, 110], [104, 102, 108, 111])
    r = run(b, pd.Series([0, 2, 2, 0]), S, 1e5)
    # 第1根：pos 2，開 105→收 102：-3×2；第2根：跳空 102→103 +1×2，盤中 103→108 +5×2；第3根平倉：跳空 108→110 +2×2
    pts = 2 * (-3) + 2 * 1 + 2 * 5 + 2 * 2
    assert r["equity"]["pnl_points"].sum() == pts
    assert r["equity"]["cost"].sum() == 4 * 10                       # 開 2 口 + 平 2 口
    t = r["trades"].iloc[0]
    assert t["pnl"] == pts * 10 - 40 and t["points"] == 110 - 105


def test_reversal_split_between_trades():
    b = bars([100, 100, 110, 120], [100, 108, 115, 125])
    r = run(b, pd.Series([0, 1, -1, 0]), S, 1e5)
    t = r["trades"]
    assert list(t["side"]) == ["多", "空"]
    assert t.iloc[0]["pnl"] == (8 + 2) * 10 - 2 * 10                # 盤中 +8、跳空 108→110 +2；開平各 1 口
    assert t.iloc[1]["pnl"] == (-5 - 5) * 10 - 2 * 10               # 盤中 110→115 −5、跳空 115→120 −5
    assert t["pnl"].sum() == pytest.approx(r["equity"]["pnl"].sum())


def test_roll_costs_two_sides_when_holding():
    b = bars([100, 100, 100], [100, 100, 100], roll=[False, False, True])
    r = run(b, pd.Series([1, 1, 1]), S, 1e5)
    assert r["equity"]["cost"].tolist() == [10, 0, 20]


def test_position_change_does_not_get_prior_gap():
    """新開倉不應拿到開盤前的跳空（那是前一根部位的）。"""
    b = bars([100, 150], [100, 150])
    r = run(b, pd.Series([0, 1]), S, 1e5)
    assert r["equity"]["pnl_points"].tolist() == [0, 0]


def test_sizing_uses_previous_bar_only():
    b = bars([100, 200, 400], [100, 200, 400])
    n = size_contracts(pd.Series([1, 1, 1]), b, S, capital=4000, mode="notional")
    assert n.tolist() == [0, 4, 2]                                   # 用前一根收盤：4000/(100×10)、4000/(200×10)


def test_metrics_basic():
    b = bars(list(range(100, 140)), list(range(101, 141)))
    m = metrics(run(b, pd.Series([1] * 40), S, 1e5))
    assert m["交易數"] == 1 and m["Sharpe"] > 0 and m["最大回撤"] <= 0


def test_ratio_adjusted_points_converted_to_raw():
    """比例法後復權：調整後價格 = 原始價 ÷ adj_factor；損益要換回實際點數。"""
    b = bars([50, 52], [51, 53])
    b["adj_factor"] = 2.0                       # 原始價是調整價的 2 倍
    r = run(b, pd.Series([1, 1]), S, 1e5)
    assert r["equity"]["pnl_points"].tolist() == [2.0, 4.0]          # (51−50)×2；跳空 (52−51)×2 + 盤中 (53−52)×2


def test_limit_lock_blocks_buy_at_limit_up_and_sell_at_limit_down():
    import numpy as np
    from futures.engine import apply_limit_lock
    target = np.array([0, 1, 1, 0, 0, -1, -1])
    lu = np.array([False, True, False, False, False, False, False])     # 第 1 根開盤漲停：買不到，延到第 2 根
    ld = np.array([False, False, False, True, False, False, False])     # 第 3 根開盤跌停：多單賣不掉，延到第 4 根
    act, blocked = apply_limit_lock(target, lu, ld)
    assert act.tolist() == [0, 0, 1, 1, 0, -1, -1]
    assert blocked.tolist() == [False, True, False, True, False, False, False]


def test_limit_lock_allows_selling_into_limit_up():
    import numpy as np
    from futures.engine import apply_limit_lock
    act, blocked = apply_limit_lock(np.array([1, 0]), np.array([False, True]), np.array([False, False]))
    assert act.tolist() == [1, 0] and not blocked.any()                  # 漲停時賣單（平多）可以成交


def test_run_uses_limit_columns():
    import numpy as np
    import pandas as pd
    from futures import engine
    from futures.specs import SPECS
    idx = pd.date_range("2024-01-01", periods=4)
    px = np.array([100.0, 110.0, 111.0, 112.0])
    bars = pd.DataFrame({"open": px, "high": px, "low": px, "close": px, "raw_open": px, "raw_close": px,
                         "limit_up": [np.nan, 110.0, 121.0, 122.0], "limit_dn": [np.nan, 90.0, 99.0, 100.0]}, index=idx)
    res = engine.run(bars, pd.Series([0, 1, 1, 1], index=idx), SPECS["TMF"], 1e6)
    assert res["equity"]["pos"].tolist() == [0, 0, 1, 1] and res["limit_blocked"] == 1
    off = engine.run(bars, pd.Series([0, 1, 1, 1], index=idx), SPECS["TMF"], 1e6, limit_lock=False)
    assert off["equity"]["pos"].tolist() == [0, 1, 1, 1]
