"""防前視偏差測試：把某日 T 之後的數據打亂，T 當天及以前的每一個中間結果都必須完全不變。

原理：如果某個計算偷看了未來，改變未來就會改變它。
打亂方式：T 之後的價格乘上隨機路徑、成交額與資金費率換成隨機值，但「哪天有沒有數據」維持不變
（上市、下架、缺口的時間點不變），這樣測到的是「數值」有沒有洩漏。
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from cq.config import Config
from cq.data import load_synthetic, clean_panel, build_universe
from cq.factors import build_dataset, compute_factors
from cq.pipeline import run_strategy
from cq.portfolio import btc_betas

CUT = pd.Timestamp("2024-09-15")            # T：此日（含）以前的結果必須不變
IS_END = pd.Timestamp("2024-06-30")


def base_cfg(**kw) -> Config:
    return replace(Config(source="synthetic", start="2023-01-01", end="2025-03-31", n_synthetic=30,
                          train_window=180, min_history=60, lockbox_start=None, drop_correlated=False), **kw)


def perturb(raw: dict, cut: pd.Timestamp, seed: int = 7) -> dict:
    rng = np.random.default_rng(seed)
    out = {k: v.copy() for k, v in raw.items()}
    fut = out["close"].index > cut
    n, m = int(fut.sum()), out["close"].shape[1]
    path = np.exp(np.cumsum(rng.normal(0, 0.08, (n, m)), axis=0))           # 隨機價格路徑
    for k in ("open", "high", "low", "close"):
        out[k].loc[fut] = out[k].loc[fut].values * path
    vol_mult = np.exp(rng.normal(0, 1.0, (n, m)))
    for k in ("volume", "quote_volume"):
        out[k].loc[fut] = out[k].loc[fut].values * vol_mult
    f = out["funding"]
    f.loc[fut] = f.loc[fut].where(f.loc[fut].isna(), rng.normal(0, 0.003, (n, m)))
    return out


def prepare(raw: dict, cfg: Config):
    p = clean_panel({k: v.copy() for k, v in raw.items()}, cfg)
    uni = build_universe(p, cfg)
    p["shortable"] = p["has_perp"]
    return p, uni


@pytest.fixture(scope="module")
def raws():
    cfg = base_cfg()
    raw = load_synthetic(cfg)
    return raw, perturb(raw, CUT)


def _past(x, cut=CUT):
    if isinstance(x.index, pd.MultiIndex):
        return x[x.index.get_level_values("date") <= cut]
    return x.loc[x.index <= cut]


def assert_same(a, b, what):
    a, b = _past(a), _past(b)
    pd.testing.assert_index_equal(a.index, b.index, obj=f"{what} index")
    if isinstance(a, pd.DataFrame):
        b = b[a.columns]
    np.testing.assert_allclose(np.asarray(a, dtype=float), np.asarray(b, dtype=float),
                               rtol=1e-9, atol=1e-12, equal_nan=True, err_msg=f"{what} 在 T 以前被未來數據影響")


def test_perturbation_actually_changes_future(raws):
    raw, pert = raws
    assert not np.allclose(raw["close"].loc[raw["close"].index > CUT].fillna(0),
                           pert["close"].loc[pert["close"].index > CUT].fillna(0))
    assert_same(raw["close"], pert["close"], "原始價格")


def test_cleaned_panel(raws):
    cfg = base_cfg()
    (p1, _), (p2, _) = prepare(raws[0], cfg), prepare(raws[1], cfg)
    for k in ("close", "quote_volume", "funding", "has_perp", "traded"):
        assert_same(p1[k], p2[k], f"清洗後 {k}")


def test_universe(raws):
    cfg = base_cfg()
    (_, u1), (_, u2) = prepare(raws[0], cfg), prepare(raws[1], cfg)
    assert_same(u1, u2, "幣池")


def test_factors(raws):
    cfg = base_cfg()
    (p1, u1), (p2, u2) = prepare(raws[0], cfg), prepare(raws[1], cfg)
    f1, f2 = compute_factors(p1, u1), compute_factors(p2, u2)
    for k in f1:
        assert_same(f1[k], f2[k], f"因子 {k}")


def test_hedge_betas(raws):
    cfg = base_cfg()
    (p1, _), (p2, _) = prepare(raws[0], cfg), prepare(raws[1], cfg)
    assert_same(btc_betas(p1, cfg), btc_betas(p2, cfg), "BTC beta")


@pytest.mark.parametrize("variant", [
    dict(),                                                         # rank，H=3
    dict(horizon=20, rebalance_every=5, portfolio_method="optimizer", tc_mult=2.0, signal_smoothing=5),  # 登記候選的形態
    dict(model_type="ew_sign"),
    dict(beta_hedge="none"),
])
def test_strategy_pipeline(raws, variant):
    """預測、目標權重、回測損益：T 以前全部不變。α 與因子固定，避免 IS 內的選擇步驟用到 T 之後的標籤。"""
    cfg = base_cfg(**variant)
    outs = []
    for raw in raws:
        p, uni = prepare(raw, cfg)
        ds = build_dataset(p, uni, cfg)
        outs.append(run_strategy(cfg, p, uni, alpha=1000.0, is_end=IS_END, dataset=ds,
                                 factors=list(ds[0].columns)))
    a, b = outs
    assert len(_past(a["pred"])) > 1000, "測試期間太短，沒有測到東西"
    assert_same(a["X"], b["X"], "特徵矩陣")
    assert_same(a["pred"], b["pred"], "預測值")
    assert_same(a["targets"], b["targets"], "目標權重")
    assert_same(a["bt"].drop(columns=["nav"]), b["bt"].drop(columns=["nav"]), "回測每日損益")


def test_labels_do_use_future(raws):
    """反向檢查：標籤本來就是未來報酬，打亂未來必須改變 T 附近的標籤，否則測試方法本身有問題。"""
    cfg = base_cfg()
    (p1, u1), (p2, u2) = prepare(raws[0], cfg), prepare(raws[1], cfg)
    _, _, f1, _ = build_dataset(p1, u1, cfg)
    _, _, f2, _ = build_dataset(p2, u2, cfg)
    near = (f1.index.get_level_values("date") > CUT - pd.Timedelta(days=cfg.horizon + cfg.exec_lag)) & \
           (f1.index.get_level_values("date") <= CUT)
    assert not np.allclose(f1[near].fillna(0), f2.reindex(f1.index)[near].fillna(0))


# ---------------------------------------------------------------------
# 專門針對「哪天有沒有數據」會洩漏的兩個清洗步驟
# ---------------------------------------------------------------------
def _single(close: list[float], start="2024-01-01") -> dict:
    idx = pd.date_range(start, periods=len(close), freq="D")
    c = pd.DataFrame({"BTCUSDT": 100.0, "XUSDT": close}, index=idx)
    qv = (c * 0 + 1e7).where(c.notna())
    return dict(open=c, high=c * 1.01, low=c * 0.99, close=c, volume=qv / c, quote_volume=qv,
                funding=(c * 0 + 1e-4).where(c.notna()))


def test_spike_filter_does_not_use_next_day():
    """單日暴漲：隔天是否回落屬於未來資訊，不能影響當天清洗後的價格。"""
    cfg = base_cfg()
    a = _single([1, 1, 1, 5, 1.2, 1.2])        # 第 4 天 +400%，隔天回落
    b = _single([1, 1, 1, 5, 5.1, 5.1])        # 同樣的第 4 天，隔天沒回落
    pa, pb = clean_panel(a, cfg), clean_panel(b, cfg)
    t = pa["close"].index[3]
    assert pa["close"].loc[t, "XUSDT"] == pb["close"].loc[t, "XUSDT"], "尖刺過濾用到了隔天的報酬"


def test_gap_fill_does_not_use_future_availability():
    """缺口補值：當天要不要補，不能取決於之後是否恢復交易（恢復 vs 下架）。"""
    cfg = base_cfg()
    a = _single([1, 1.1, 1.2, np.nan, 1.3, 1.4])        # 缺一天後恢復
    b = _single([1, 1.1, 1.2, np.nan, np.nan, np.nan])  # 缺口後就下架
    pa, pb = clean_panel(a, cfg), clean_panel(b, cfg)
    t = pa["close"].index[3]
    va, vb = pa["close"].loc[t, "XUSDT"], pb["close"].loc[t, "XUSDT"]
    assert (np.isnan(va) and np.isnan(vb)) or va == vb, "缺口補值取決於之後是否恢復交易"
