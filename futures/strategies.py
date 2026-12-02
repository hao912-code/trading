"""策略庫：每個策略回傳方向訊號 units（−1~1），只用前一根收盤（含）以前的資訊 —— 一律在最後 shift(1)。

每個策略附帶事先宣告的參數網格（PARAM_GRIDS），研究流程只在這些網格內、只用樣本內挑選。
bars 種類：
  daily   ：日 K（夜盤＋日盤合併）
  session ：session K（夜盤、日盤交錯）；可只在特定時段持倉
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _rsi(c: pd.Series, n: int) -> pd.Series:
    d = c.diff()
    up, dn = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean(), (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def _hold(entry: pd.Series, exit_: pd.Series) -> pd.Series:
    """進場訊號 → 持有直到出場訊號（狀態機）。entry/exit 為 bool；同時出現以出場優先。"""
    state, out = 0.0, np.zeros(len(entry))
    for i, (e, x) in enumerate(zip(entry.values, exit_.values)):
        if x:
            state = 0.0
        elif e:
            state = 1.0
        out[i] = state
    return pd.Series(out, index=entry.index)


# ---------------------------------------------------------------- 日 K
def ma_cross(b, fast=20, slow=60, side="ls"):
    c = b["close"]
    u = np.sign(c.rolling(fast).mean() - c.rolling(slow).mean())
    if side == "long":
        u = u.clip(lower=0)
    return u.shift(1)


def donchian(b, n_entry=55, n_exit=20, side="ls"):
    c, h, l = b["close"], b["high"], b["low"]
    long_in, long_out = c > h.rolling(n_entry).max().shift(1), c < l.rolling(n_exit).min().shift(1)
    lg = _hold(long_in, long_out)
    if side == "long":
        return lg.shift(1)
    short_in, short_out = c < l.rolling(n_entry).min().shift(1), c > h.rolling(n_exit).max().shift(1)
    return (lg - _hold(short_in, short_out)).clip(-1, 1).shift(1)


def tsmom(b, lookback=60, side="ls"):
    u = np.sign(b["close"].diff(lookback))
    if side == "long":
        u = u.clip(lower=0)
    return u.shift(1)


def rsi_revert(b, n=2, lo=10, trend=200):
    """長線多頭（收盤 > 均線）裡的短線超賣買進；RSI 回到 50 以上出場。只做多。"""
    c = b["close"]
    r = _rsi(c, n)
    up = c > c.rolling(trend).mean()
    return _hold((r < lo) & up, (r > 50) | ~up).shift(1)


def bollinger_revert(b, n=20, k=2.0, side="ls"):
    c = b["close"]
    z = (c - c.rolling(n).mean()) / c.rolling(n).std()
    lg = _hold(z < -k, z > 0)
    if side == "long":
        return lg.shift(1)
    return (lg - _hold(z > k, z < 0)).clip(-1, 1).shift(1)


# ---------------------------------------------------------------- session K
def _session_mask(b, which):
    return (b["session"] == which).astype(float)


def session_only(b, which="night", trend=0):
    """只在夜盤（或日盤）持有多單；trend>0 時加上「前一根收盤在 trend 根均線之上」的濾網。"""
    u = _session_mask(b, which)
    if trend:
        c = b["close"]
        u = u * (c > c.rolling(trend).mean()).astype(float).shift(1)      # 濾網本身也只用前一根資訊
    return u                                                              # 時段是事先已知的，不需 shift


def gap_fade(b, k=1.0, vol_n=40):
    """日盤反向操作夜盤的大幅波動：夜盤報酬 > k 倍標準差 → 日盤放空，反之做多。"""
    c, o = b["close"], b["open"]
    sess_ret = c / o - 1
    sd = sess_ret.rolling(vol_n, min_periods=vol_n // 2).std()
    night = b["session"] == "night"
    sig = pd.Series(0.0, index=b.index)
    z = (sess_ret / sd).where(night)
    sig[night] = -np.sign(z[night]) * (z[night].abs() > k)
    out = sig.shift(1)                                                    # 夜盤收盤後決定，用在下一根（日盤）
    return out.where(b["session"] == "day", 0.0)


def nq_lead(b, nq: pd.DataFrame, k=0.0):
    """日盤方向 = 美國前一交易日 NQ 報酬的方向（|報酬| > k 才進場）。
    NQ 日 K 以美國日期標記，美國日期 D−1 的收盤（台北 D 日清晨）早於台指 D 日日盤 08:45 開盤 → 可用。"""
    r = nq["close"].pct_change()
    dates = pd.to_datetime(b["date"])
    prev = r.reindex(pd.date_range(r.index.min(), dates.max() + pd.Timedelta(days=1))).ffill()
    # 只能用美國日期 < 台灣日期 D 的 NQ 收盤
    x = prev.reindex(dates - pd.Timedelta(days=1)).values
    u = pd.Series(np.sign(x) * (np.abs(x) > k), index=b.index).fillna(0.0)
    return u.where(b["session"] == "day", 0.0)


STRATEGIES = {
    "ma_cross": ("daily", ma_cross), "donchian": ("daily", donchian), "tsmom": ("daily", tsmom),
    "rsi_revert": ("daily", rsi_revert), "bollinger_revert": ("daily", bollinger_revert),
    "session_only": ("session", session_only), "gap_fade": ("session", gap_fade), "nq_lead": ("session", nq_lead),
}

PARAM_GRIDS = {
    "ma_cross": [dict(fast=f, slow=s, side=sd) for f in (5, 10, 20) for s in (40, 60, 120) for sd in ("ls", "long")],
    "donchian": [dict(n_entry=e, n_exit=x, side=sd) for e in (20, 55, 100) for x in (10, 20) for sd in ("ls", "long")],
    "tsmom": [dict(lookback=l, side=sd) for l in (20, 60, 120, 250) for sd in ("ls", "long")],
    "rsi_revert": [dict(n=n, lo=lo, trend=t) for n in (2, 3) for lo in (5, 10, 20) for t in (100, 200)],
    "bollinger_revert": [dict(n=n, k=k, side=sd) for n in (10, 20) for k in (1.5, 2.0, 2.5) for sd in ("ls", "long")],
    "session_only": [dict(which=w, trend=t) for w in ("night", "day") for t in (0, 20, 60)],
    "gap_fade": [dict(k=k, vol_n=v) for k in (0.5, 1.0, 1.5, 2.0) for v in (20, 60)],
    "nq_lead": [dict(k=k) for k in (0.0, 0.005, 0.01, 0.02)],
}
