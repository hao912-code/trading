"""order book 成本計算的單元測試（不需網路）。"""
import numpy as np
import pandas as pd
import pytest

from cq.config import Config
from cq.costdata import book_metrics, model_cost_bps, analyze, _eligible


BIDS = [[99.0, 100], [98.0, 200], [97.0, 1000]]      # 名目：9900, 19600, 97000
ASKS = [[101.0, 100], [102.0, 200], [103.0, 1000]]   # 名目：10100, 20400, 103000


def test_spread_and_mid():
    m = book_metrics(BIDS, ASKS)
    assert m["mid"] == 100.0
    assert m["half_spread_bps"] == pytest.approx(100.0)          # (101-99)/2/100 = 1%


def test_walk_within_first_level():
    m = book_metrics(BIDS, ASKS, sizes=(5050,))
    assert m["slip_buy_5k_bps"] == pytest.approx(100.0)          # 全在 101 成交 → 相對中價 +1%


def test_walk_across_levels():
    m = book_metrics(BIDS, ASKS, sizes=(20_000,))
    qty = 100 + (20_000 - 10_100) / 102.0
    assert m["slip_buy_20k_bps"] == pytest.approx((20_000 / qty - 100) / 100 * 1e4)
    qty_s = 100 + (20_000 - 9_900) / 98.0
    assert m["slip_sell_20k_bps"] == pytest.approx((100 - 20_000 / qty_s) / 100 * 1e4)


def test_insufficient_depth_is_nan():
    m = book_metrics(BIDS, ASKS, sizes=(1_000_000,))
    assert np.isnan(m["slip_buy_1000k_bps"]) and np.isnan(m["slip_sell_1000k_bps"])


def test_depth_bands():
    m = book_metrics(BIDS, ASKS, depth_bps=(150, 250))
    assert m["depth_ask_150bps"] == pytest.approx(10_100)       # 只有 101 在 +1.5% 內
    assert m["depth_bid_250bps"] == pytest.approx(9_900 + 19_600)


def test_crossed_or_empty_book_invalid():
    assert not book_metrics([[101, 1]], [[100, 1]])["valid"]
    assert not book_metrics([], ASKS)["valid"]


def test_model_cost_matches_backtest_formula():
    cfg = Config()
    assert model_cost_bps(50_000, 5e6, cfg) == pytest.approx(cfg.half_spread_bps + cfg.impact_coef * np.sqrt(0.01) * 1e4)


def test_eligible_filters():
    assert _eligible("BTCUSDT", "USDT") and _eligible("1000PEPEUSDT", "USDT")
    assert not _eligible("USDCUSDT", "USDT") and not _eligible("PAXGUSDT", "USDT") and not _eligible("BTCUPUSDT", "USDT")


def test_analyze_end_to_end(tmp_path):
    rows = []
    for i, (sym, vol) in enumerate([("AUSDT", 1e9), ("BUSDT2", 5e7), ("CUSDT", 6e6)] * 2):
        m = book_metrics(BIDS, ASKS)
        rows.append({"ts_utc": f"2026-12-0{1 + i // 3}T00:00:00+00:00", "round": 0, "market": "spot",
                     "symbol": sym, "quote_vol_24h": vol, **m})
    d = tmp_path / "2026" / "12" / "01"
    d.mkdir(parents=True)
    pd.DataFrame(rows).drop(columns="valid").to_csv(d / "000000_spot.csv.gz", index=False, compression="gzip")
    tab = analyze(Config(out_dir=str(tmp_path / "out")), out_dir=str(tmp_path))
    assert len(tab) == 3 and np.allclose(tab["半價差中位(bps)"], 100.0)
