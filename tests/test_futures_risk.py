import numpy as np
import pandas as pd

from futures import risk


def test_compound_drawdown():
    r = pd.Series([0.10, -0.50, 0.20], index=pd.date_range("2024-01-01", periods=3))
    assert abs(risk.comp_mdd(r) - (-0.50)) < 1e-12               # 1.1 → 0.55：從高點跌 50%


def test_budget_leverage_hits_budget_and_scales():
    rng = np.random.default_rng(0)
    r = pd.Series(rng.normal(0.0005, 0.02, 2000), index=pd.date_range("2010-01-01", periods=2000))
    k = risk.budget_leverage(r, 0.15)
    w = risk._boot_worst(risk._boot_paths(r), k)
    assert 0 < k < 4 and abs(w + 0.15) < 0.005
    assert risk.budget_leverage(r * 2, 0.15) < k                  # 波動加倍 → 槓桿變小


def test_risk_parity_uses_only_past_and_monthly():
    idx = pd.bdate_range("2020-01-01", periods=300)
    rng = np.random.default_rng(1)
    R = pd.DataFrame({"a": rng.normal(0, 0.01, 300), "b": rng.normal(0, 0.03, 300)}, index=idx)
    w = risk.risk_parity(R)
    assert np.allclose(w.sum(axis=1).iloc[100:], 1)
    late = w.iloc[150:]
    assert (late["a"] > late["b"]).all()                         # 低波動成分權重較大
    assert w.groupby(w.index.to_period("M")).nunique().max().max() == 1   # 月內權重不變
    R2 = R.copy()
    R2.iloc[200:] *= 10                                           # 改未來資料不影響過去權重
    assert np.allclose(risk.risk_parity(R2).iloc[:200].values, w.iloc[:200].values)
