"""所有策略家族的防前視測試（自動涵蓋 STRATEGIES 與 INTRADAY 中的每一個，包含 AI 之後新增的）。

第 t 根的部位只能用第 t−1 根收盤（含）以前的資訊 → 把第 T 根（含）之後的價格打亂，T 以前（含 T）的訊號必須不變。
"""
import numpy as np
import pandas as pd
import pytest

from futures.strategies import STRATEGIES, PARAM_GRIDS, INTRADAY, INTRADAY_GRIDS, NEEDS, CHIP_FEATURES


def _daily(n=900, seed=0):
    rng = np.random.default_rng(seed)
    c = 10000 * np.exp(np.cumsum(rng.normal(0, 0.012, n)))
    o = c * np.exp(rng.normal(0, 0.004, n))
    d = pd.DataFrame({"open": o, "close": c, "high": np.maximum(o, c) * 1.005, "low": np.minimum(o, c) * 0.995,
                      "volume": rng.integers(1000, 5000, n).astype(float)}, index=pd.bdate_range("2018-01-01", periods=n))
    d["date"] = d.index
    d["raw_close"], d["raw_open"] = d["close"], d["open"]
    return d


def _sessions(n_days=500, seed=1):
    d = _daily(n_days * 2, seed).reset_index(drop=True)
    days = pd.bdate_range("2018-01-01", periods=n_days)
    d["date"] = np.repeat(days, 2)
    d["session"] = np.tile(["night", "day"], n_days)
    return d


def _intraday(n_days=60, per=60, seed=2):
    rng = np.random.default_rng(seed)
    n = n_days * per
    c = 20000 * np.exp(np.cumsum(rng.normal(0, 0.001, n)))
    o = np.r_[c[0], c[:-1]] * np.exp(rng.normal(0, 0.0003, n))
    d = pd.DataFrame({"open": o, "close": c, "high": np.maximum(o, c) * 1.0005, "low": np.minimum(o, c) * 0.9995})
    d["date"] = np.repeat(pd.bdate_range("2026-01-01", periods=n_days), per)
    d["session"] = "day"
    return d


def _perturb(b, T, seed=9):
    rng = np.random.default_rng(seed)
    x = b.copy()
    k = len(x) - T
    m = np.exp(np.cumsum(rng.normal(0, 0.05, k)))
    for c in ("open", "high", "low", "close"):
        x.loc[x.index[T:], c] = x[c].values[T:] * m
    if "volume" in x:
        x.loc[x.index[T:], "volume"] = rng.integers(1, 99999, k)
    return x


def _chips(dates, seed=11):
    rng = np.random.default_rng(seed)
    idx = pd.DatetimeIndex(sorted(set(pd.to_datetime(dates))))
    return pd.DataFrame(rng.normal(0, 1, (len(idx), len(CHIP_FEATURES))), index=idx, columns=CHIP_FEATURES)


def _perturb_chips(c, cut_date, seed=12):
    rng = np.random.default_rng(seed)
    x = c.copy()
    m = x.index >= cut_date
    x.loc[m] = rng.normal(0, 3, (int(m.sum()), x.shape[1]))
    return x


def _nq():
    n = _daily(3000, 5)
    n.index = pd.bdate_range("2016-01-01", periods=3000)
    return n


def _vix(seed=31):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2016-01-01", periods=3000)
    v = 18 * np.exp(pd.Series(rng.normal(0, 0.08, 3000)).ewm(span=30).mean().values * 4)
    return pd.DataFrame({"vix": v, "vix3m": v / (0.95 + rng.normal(0, 0.06, 3000))}, index=idx)


CASES = [(f, kind, PARAM_GRIDS[f]) for f, (kind, _) in STRATEGIES.items()] + \
        [(f, "intraday", INTRADAY_GRIDS[f]) for f in INTRADAY]


@pytest.mark.parametrize("family,kind,grid", CASES, ids=[c[0] for c in CASES])
def test_no_lookahead(family, kind, grid):
    b = {"daily": _daily, "session": _sessions, "intraday": _intraday}[kind]()
    fn = INTRADAY[family] if kind == "intraday" else STRATEGIES[family][1]
    need = NEEDS.get(family)
    for prm in grid[:: max(1, len(grid) // 4)]:                   # 每個家族抽幾組參數
        for T in (len(b) // 3, len(b) // 2, 2 * len(b) // 3):
            if need == "chips":
                # 籌碼表第 D 列是「D 日日盤開盤前已知」→ 第 T 根所屬交易日（含）之後的籌碼也一起打亂
                cut = pd.Timestamp(b["date"].iloc[T])
                c0 = _chips(b["date"])
                a, z = fn(b, c0, **prm), fn(_perturb(b, T), _perturb_chips(c0, cut), **prm)
                # 第 T 根若是日盤，它所屬交易日的籌碼（開盤前已知）被打亂後本來就可能改變 → 只比較到 T 之前
                pd.testing.assert_series_equal(a.iloc[:T].fillna(0), z.iloc[:T].fillna(0), check_names=False,
                                               obj=f"{family} {prm} 在第 {T} 根以前被未來數據影響")
                continue
            extra = (_nq(),) if need == "nq" else (_nq()["close"],) if need == "fx" else (_vix(),) if need == "vix" else ()
            a = fn(b, *extra, **prm)
            z = fn(_perturb(b, T), *extra, **prm)
            pd.testing.assert_series_equal(a.iloc[:T + 1].fillna(0), z.iloc[:T + 1].fillna(0), check_names=False,
                                           obj=f"{family} {prm} 在第 {T} 根以前被未來數據影響")
            assert a.abs().max() <= 1 + 1e-9, "訊號必須在 −1～1 之間"


@pytest.mark.parametrize("family", list(INTRADAY))
def test_intraday_flat_at_session_end(family):
    b = _intraday()
    u = INTRADAY[family](b, **INTRADAY_GRIDS[family][0])
    last = b["date"].ne(b["date"].shift(-1))
    assert (u[last] == 0).all(), "當沖策略在時段最後一根必須沒有部位"


@pytest.mark.parametrize("family", ["twd_flow", "nq_trend"])
def test_external_series_timing(family):
    """H14/H15：第 D 根只能用日期 ≤（前一個交易日 P）− 1 日的外部收盤 → 把 P 日（含）以後的外部數據打亂，第 D 根（含）以前不變。"""
    b = _daily()
    fn = STRATEGIES[family][1]
    ext = _nq()
    rng = np.random.default_rng(21)
    for prm in PARAM_GRIDS[family]:
        for T in (300, 450, 600):
            P = pd.Timestamp(b["date"].iloc[T - 1])
            pert = ext.copy()
            m = pert.index >= P
            pert.loc[m, "close"] = pert.loc[m, "close"].values * np.exp(np.cumsum(rng.normal(0, 0.05, int(m.sum()))))
            arg0, arg1 = (ext, pert) if family == "nq_trend" else (ext["close"], pert["close"])
            a, z = fn(b, arg0, **prm), fn(b, arg1, **prm)
            pd.testing.assert_series_equal(a.iloc[:T + 1], z.iloc[:T + 1], check_names=False,
                                           obj=f"{family} {prm} 第 {T} 根用到 P 日以後的外部數據")
            assert a.abs().max() <= 1 and a.iloc[T + 50:].abs().sum() > 0


@pytest.mark.parametrize("family,bars", [("vix_term", _daily), ("night_vix", _sessions)])
def test_vix_timing(family, bars):
    """H16/H17：交易日 D 只能用美國日期 ≤（前一交易日 P）− 1 日的 VIX → 打亂 P 日（含）以後的 VIX，D 日（含）以前不變；
    但打亂 P − 1 日以前的 VIX 必須會影響訊號（確認測試本身抓得到東西）。"""
    b, fn, ext = bars(), STRATEGIES[family][1], _vix()
    days = pd.DatetimeIndex(pd.to_datetime(b["date"]).unique())
    rng = np.random.default_rng(32)
    dates = pd.to_datetime(b["date"]).values
    for prm in PARAM_GRIDS[family]:
        a = fn(b, ext, **prm)
        assert set(a.unique()) <= {-1.0, 0.0, 1.0} and a.abs().sum() > 0
        for T in range(200, 460, 13):
            P = days[T - 1]
            pert = ext.copy()
            m = pert.index >= P
            pert.loc[m] = pert.loc[m].values * np.exp(rng.normal(0, 0.5, (int(m.sum()), 2)))
            keep = dates <= days[T].to_datetime64()
            z = fn(b, pert, **prm)
            pd.testing.assert_series_equal(a[keep], z[keep], check_names=False, obj=f"{family} {prm} D={days[T]} 用到 P 日以後的 VIX")
            assert (a[~keep] != z[~keep]).any()


def test_night_vix_only_night():
    b = _sessions()
    for prm in PARAM_GRIDS["night_vix"]:
        assert (STRATEGIES["night_vix"][1](b, _vix(), **prm)[(b["session"] == "day").values] == 0).all()
