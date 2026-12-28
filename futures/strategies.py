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


# ---------------------------------------------------------------- 分 K（當沖：每個時段收盤前平倉）
def _session_key(b):
    """時段鍵：台指分 K 用（交易日, 日盤/夜盤），其他用交易日。"""
    return b["date"].astype(str) + "|" + b["session"].astype(str) if "session" in b.columns else b["date"].astype(str)


def _flat_at_session_end(u: pd.Series, key: pd.Series) -> pd.Series:
    """每個時段的最後一根不持倉 → 部位在最後一根開盤平掉，不留倉到下一個時段。"""
    last = key.ne(key.shift(-1))
    return u.where(~last, 0.0)


def orb(b, n=30, side="ls"):
    """開盤區間突破：時段前 n 根的高低點；之後收盤突破高點做多、跌破低點做空（每個時段只進場一次），收盤前平倉。"""
    key = _session_key(b)
    k = b.groupby(key).cumcount()
    rh = b["high"].where(k < n).groupby(key).cummax().groupby(key).ffill()
    rl = b["low"].where(k < n).groupby(key).cummin().groupby(key).ffill()
    sig = pd.Series(np.where(b["close"] > rh, 1.0, np.where(b["close"] < rl, -1.0, np.nan)), index=b.index)
    sig[k < n] = np.nan                                    # 區間形成期間不判斷
    first = sig.groupby(key).transform(lambda s: s.dropna().iloc[0] if s.notna().any() else 0.0)
    started = sig.notna().groupby(key).cummax()
    u = (first * started).astype(float)
    if side == "long":
        u = u.clip(lower=0)
    u = u.groupby(key).shift(1).fillna(0.0)                # 第 t 根收盤確認 → 第 t+1 根開盤進場；不跨時段
    return _flat_at_session_end(u, key)


def open_drive(b, n=30, min_move=0.0):
    """開盤動能延續：時段前 n 根的漲跌方向決定剩餘時間的方向（|報酬| > min_move 才做），收盤前平倉。"""
    key = _session_key(b)
    k = b.groupby(key).cumcount()
    first_open = b["open"].groupby(key).transform("first")
    ret_n = (b["close"] / first_open - 1).where(k == n - 1).groupby(key).ffill()
    u = (np.sign(ret_n) * (ret_n.abs() > min_move)).where(k >= n - 1, 0.0).fillna(0.0)
    u = u.groupby(key).shift(1).fillna(0.0)
    return _flat_at_session_end(u, key)


INTRADAY = {"orb": orb, "open_drive": open_drive}
INTRADAY_GRIDS = {
    "orb": [dict(n=n, side=s) for n in (5, 15, 30, 60) for s in ("ls", "long")],
    "open_drive": [dict(n=n, min_move=m) for n in (5, 15, 30, 60) for m in (0.0, 0.002)],
}
# 60 分 K 的網格（以根數計）
INTRADAY_GRIDS_60M = {
    "orb": [dict(n=n, side=s) for n in (1, 2, 3) for s in ("ls", "long")],
    "open_drive": [dict(n=n, min_move=m) for n in (1, 2, 3) for m in (0.0, 0.002)],
}


# ---------------------------------------------------------------- 籌碼多因子（session K，只在日盤持倉）
# chipf：以台指交易日 D 為索引的因子表，第 D 列只含 D 日日盤開盤前已知的資訊（見 futures/chips.py）
CHIP_PRIOR = {"lt10_inst_net": 1, "lt10_inst_chg5": 1, "pc_oi": 1, "sox_ret": 1, "tsm_ret": 1, "twd_ret": 1}
CHIP_FEATURES = ["lt10_net", "lt10_net_chg5", "lt10_inst_net", "lt10_inst_chg5", "lt5_near_net", "pc_oi", "pc_oi_chg5",
                 "pc_vol", "pc_vol_z20", "adr_premium", "sox_ret", "tsm_ret", "twd_ret"]


def _zscore_past(x: pd.DataFrame, win: int) -> pd.DataFrame:
    """只用到當列為止的資料做標準化（當列本身已是開盤前已知的資訊）。"""
    m = x.rolling(win, min_periods=max(20, win // 3)).mean()
    s = x.rolling(win, min_periods=max(20, win // 3)).std()
    return ((x - m) / s).clip(-4, 4)


def _to_day_rows(b: pd.DataFrame, by_date: pd.Series) -> pd.Series:
    """把「每個交易日一個值」放到該日的日盤那一根；夜盤一律 0。"""
    v = pd.to_datetime(b["date"]).map(by_date).astype(float).fillna(0.0)
    return pd.Series(np.where(b["session"] == "day", v, 0.0), index=b.index)


def _day_session_returns(b: pd.DataFrame) -> pd.Series:
    d = b[b["session"] == "day"]
    return pd.Series((d["close"] / d["open"] - 1).values, index=pd.to_datetime(d["date"]).values)


def chip_composite(b, chipf, side="ls", z=250):
    """H3：事先決定方向的籌碼因子等權合成；合成值 > 0 做多、< 0 做空（只做多版則不做空），只在日盤。"""
    cols = [c for c in CHIP_PRIOR if c in chipf]
    zf = _zscore_past(chipf[cols], z) * pd.Series(CHIP_PRIOR)[cols]
    comp = zf.mean(axis=1, skipna=True)
    u = np.sign(comp).fillna(0.0)
    if side == "long":
        u = u.clip(lower=0)
    return _to_day_rows(b, u)


def chip_ridge(b, chipf, train_years=4, alpha=100.0, side="ls", retrain=21):
    """H4：walk-forward Ridge 預測日盤報酬。第 D 日的模型只用 D 之前已實現的日盤報酬訓練。"""
    from sklearn.linear_model import Ridge
    y_all = _day_session_returns(b)
    dates = pd.DatetimeIndex(sorted(set(pd.to_datetime(b["date"]))))
    feats = chipf.reindex(dates)[[c for c in CHIP_FEATURES if c in chipf]].copy()
    night = b[b["session"] == "night"]
    feats["night_ret"] = pd.Series((night["close"] / night["open"] - 1).values,
                                   index=pd.to_datetime(night["date"]).values).reindex(dates)      # D 日夜盤在日盤前收盤
    dclose = b[b["session"] == "day"].set_index(pd.to_datetime(b.loc[b["session"] == "day", "date"]))["close"]
    feats["mom_20"] = (dclose / dclose.shift(20) - 1).shift(1).reindex(dates)                      # 用到 D−1 收盤
    X = _zscore_past(feats, 250).fillna(0.0)
    y = y_all.reindex(dates)
    pred = pd.Series(np.nan, index=dates)
    win = pd.Timedelta(days=int(365 * train_years))
    model, last_fit, coefs = None, None, {}
    for i, d in enumerate(dates):
        if model is None or (last_fit is not None and i - last_fit >= retrain):
            tr = (dates < d) & (dates >= d - win) & y.notna().values
            if tr.sum() >= 120:
                model = Ridge(alpha=alpha).fit(X.values[tr], y.values[tr])
                last_fit = i
                coefs[d] = pd.Series(model.coef_, index=X.columns)          # 診斷：記錄每次訓練的權重
        if model is not None:
            pred.iloc[i] = model.predict(X.values[i:i + 1])[0]
    u = np.sign(pred).fillna(0.0)
    if side == "long":
        u = u.clip(lower=0)
    out = _to_day_rows(b, u)
    out.attrs["coefs"] = pd.DataFrame(coefs).T                              # 每次重新訓練的權重（列 = 訓練日）
    return out


def weight_diagnostics(coefs: pd.DataFrame) -> dict:
    """權重是否被少數因子主導：各因子平均 |權重| 佔比、最大單一佔比的分布、方向穩定度（與多數方向一致的比例）。"""
    if coefs is None or coefs.empty:
        return {}
    share = coefs.abs().div(coefs.abs().sum(axis=1), axis=0)
    sign_major = np.sign(coefs.mean())
    stab = (np.sign(coefs) == sign_major).mean()
    return {
        "n_fits": int(len(coefs)),
        "max_share_median": float(share.max(axis=1).median()), "max_share_p90": float(share.max(axis=1).quantile(0.9)),
        "by_factor": [{"factor": k, "avg_share": float(share[k].mean()), "avg_weight": float(coefs[k].mean()),
                       "sign_stability": float(stab[k]), "latest": float(coefs[k].iloc[-1])}
                      for k in share.mean().sort_values(ascending=False).index],
        "equal_share": 1.0 / coefs.shape[1],
    }


# H5：方向與因子由樣本內 IC（|t| ≥ 2）機械化決定，2026-12-04 事先登記（見 research_log.md）；不得依樣本外修改
CHIP_IS_SELECT = {"lt10_net": 1, "lt10_net_chg5": 1, "lt10_inst_net": 1, "lt10_inst_chg5": 1, "sox_ret": -1}


def chip_is_select(b, chipf, side="ls", z=250, k=0.0):
    """H5：樣本內篩選出的籌碼因子等權合成；|合成值| > k 才進場，只在日盤。"""
    cols = [c for c in CHIP_IS_SELECT if c in chipf]
    zf = _zscore_past(chipf[cols], z) * pd.Series(CHIP_IS_SELECT)[cols]
    comp = zf.mean(axis=1, skipna=True)
    u = (np.sign(comp) * (comp.abs() > k)).fillna(0.0)
    if side == "long":
        u = u.clip(lower=0)
    return _to_day_rows(b, u)


# H6：大額交易人部位水準，週頻調整，全天持有（日 K）；2026-12-05 事先登記
CHIP_LEVELS = ["lt10_net", "lt10_inst_net", "lt5_near_net"]


def chip_weekly(b, chipf, side="ls", z=250, every=5):
    """H6：每 every 個交易日依大額交易人淨部位水準（等權 z 分數）決定方向，期間夜盤＋日盤全天持有。
    日 K 第 D 根在 D−1 日 15:00（夜盤）開盤，此時 D−1 的籌碼尚未公布 → 只用 D−2 日（含）以前的籌碼。"""
    dates = pd.DatetimeIndex(pd.to_datetime(b["date"]))
    cols = [c for c in CHIP_LEVELS if c in chipf]
    comp = _zscore_past(chipf[cols], z).mean(axis=1, skipna=True)
    comp = comp.shift(1).reindex(dates)                                  # chipf 第 D 列是 D−1 公布 → 再退一日
    sig = np.sign(comp)
    if side == "long":
        sig = sig.clip(lower=0)
    pos_i = np.arange(len(dates))
    held = pd.Series(np.where(pos_i % every == 0, sig.values, np.nan), index=dates).ffill().fillna(0.0)
    return pd.Series(held.values, index=b.index)


STRATEGIES["chip_composite"] = ("session", chip_composite)
STRATEGIES["chip_ridge"] = ("session", chip_ridge)
PARAM_GRIDS["chip_composite"] = [dict(side=s, z=z) for s in ("ls", "long") for z in (120, 250)]
PARAM_GRIDS["chip_ridge"] = [dict(train_years=t, alpha=a, side=s) for t in (2, 4) for a in (10.0, 100.0) for s in ("ls", "long")]
STRATEGIES["chip_is_select"] = ("session", chip_is_select)
STRATEGIES["chip_weekly"] = ("daily", chip_weekly)
PARAM_GRIDS["chip_weekly"] = [dict(side=s, z=z, every=n) for s in ("ls", "long") for z in (120, 250) for n in (5, 10)]
PARAM_GRIDS["chip_is_select"] = [dict(side=s, z=z, k=k) for s in ("ls", "long") for z in (120, 250) for k in (0.0, 0.5)]
NEEDS = {"nq_lead": "nq", "chip_composite": "chips", "chip_ridge": "chips", "chip_is_select": "chips", "chip_weekly": "chips"}       # 需要額外資料的家族


# ---------------------------------------------------------------- 日曆資金流（日 K；2026-12-07 事先登記 H7、H8）
# 部位只取決於交易日曆（期交所／交易所事先公布），不用任何價格 → 不需 shift（同「時段已知」的例外）。
def _trading_dates(b) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(pd.to_datetime(b["date"])).normalize()


def _extend_calendar(d: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """數據最後一天之後的交易日尚未出現 → 以平日補到下個月底（近似事先公布的日曆），計算完再截掉。"""
    tail = pd.bdate_range(d[-1] + pd.Timedelta(days=1), (d[-1] + pd.offsets.MonthEnd(2)))
    return d.append(tail)


def turn_of_month(b, pre=1, post=3):
    """H7 月初效應：持有當月最後 pre 個交易日到次月前 post 個交易日，只做多。"""
    d = _trading_dates(b)
    n = len(d)
    ext = _extend_calendar(d)
    per = ext.to_period("M").astype(str).values
    one = pd.Series(1, index=np.arange(len(ext)))
    from_start = one.groupby(per).cumcount().values
    from_end = one[::-1].groupby(per[::-1]).cumcount().values[::-1]
    u = ((from_end < pre) | (from_start < post)).astype(float)[:n]
    # 數據第一個月若不完整，「月初第 k 天」會算錯 → 第一個月不持倉
    first_month = per[:n] == per[0]
    u[first_month] = 0.0
    return pd.Series(u, index=b.index)


def pre_holiday(b, pre=1, post=0, min_skip=1):
    """H8 長假前效應：與下一個交易日之間跳過 ≥ min_skip 個平日的交易日 = 假期前最後一日；
    持有其前 pre 個交易日（含當日），post=1 時再持有假期後第一個交易日。只做多。"""
    d = _trading_dates(b)
    n = len(d)
    ext = _extend_calendar(d)
    a = ext.values.astype("datetime64[D]")
    skip = np.busday_count(a[:-1] + np.timedelta64(1, "D"), a[1:])                          # 相鄰交易日之間跳過的平日數
    last = np.r_[skip >= min_skip, False]
    u = np.zeros(len(ext))
    for j in np.flatnonzero(last):
        u[max(0, j - pre + 1): j + 1 + post] = 1.0
    return pd.Series(u[:n], index=b.index)


STRATEGIES["turn_of_month"] = ("daily", turn_of_month)
STRATEGIES["pre_holiday"] = ("daily", pre_holiday)
PARAM_GRIDS["turn_of_month"] = [dict(pre=p, post=q) for p in (1, 2, 3) for q in (2, 3, 4)]
PARAM_GRIDS["pre_holiday"] = [dict(pre=p, post=q, min_skip=m) for p in (1, 2, 3) for q in (0, 1) for m in (1, 2)]


# ---------------------------------------------------------------- H12（2026-12-14 事先登記）：趨勢＋長假前疊加，只用於台指
# 事先無法知道的停市（颱風、原因未確認）：計算假期時視為交易日，避免前視（PR #1 審查註記）
UNSCHEDULED_CLOSURES = pd.DatetimeIndex(["2016-09-27", "2016-09-28", "2024-07-24", "2024-07-25",
                                         "2024-10-02", "2024-10-03", "2026-10-23"])


def holiday_window(b, pre=1, post=0, min_skip=2):
    """長假窗口（同 H8 定義），但排除事先無法知道的停市。只看交易日曆，不需 shift。"""
    d = _trading_dates(b)
    n = len(d)
    ext = _extend_calendar(d)
    cal = ext.union(UNSCHEDULED_CLOSURES[(UNSCHEDULED_CLOSURES > d[0]) & (UNSCHEDULED_CLOSURES < ext[-1])])
    a = cal.values.astype("datetime64[D]")
    skip = np.busday_count(a[:-1] + np.timedelta64(1, "D"), a[1:])
    last = np.r_[skip >= min_skip, False]
    w = np.zeros(len(cal))
    for j in np.flatnonzero(last):
        w[max(0, j - pre + 1): j + 1 + post] = 1.0
    w = pd.Series(w, index=cal).reindex(ext).values           # 停市日本身不在數據裡，丟掉
    return pd.Series(w[:n], index=b.index)


TREND_BASES = {"ma5_60_long": (ma_cross, dict(fast=5, slow=60, side="long")),
               "tsmom20_long": (tsmom, dict(lookback=20, side="long"))}


def trend_holiday(b, base="ma5_60_long", pre=1, post=0):
    """H12：部位 = max(趨勢訊號（已 shift）, 長假窗口)，只做多。"""
    fn, prm = TREND_BASES[base]
    trend = fn(b, **prm).fillna(0.0)
    return np.maximum(trend, holiday_window(b, pre=pre, post=post, min_skip=2))


STRATEGIES["trend_holiday"] = ("daily", trend_holiday)
PARAM_GRIDS["trend_holiday"] = [dict(base=s, pre=p, post=q) for s in TREND_BASES for p in (1, 2, 3) for q in (0, 1)]
TX_ONLY = {"trend_holiday"}                                   # 假期日曆（含停市排除清單）只適用台指


# ---------------------------------------------------------------- H14、H15（2026-12-21 事先登記）：外部趨勢 → 台指，只用於台指
def _external_cutoffs(b) -> pd.DatetimeIndex:
    """日 K 第 D 根在前一個交易日 P 的 15:00 開盤 → 只能用日期 ≤ P − 1 個日曆日的外部收盤價。
    P 取數據裡的前一列（遇到資料缺口只會更保守）；第一列沒有 P → NaT。"""
    d = _trading_dates(b)
    return pd.DatetimeIndex(pd.Series(d).shift(1) - pd.Timedelta(days=1))


def _external_momentum(b, s: pd.Series, lookback: int) -> np.ndarray:
    """外部序列 s（以其交易日為索引的收盤價）過去 lookback 個交易日的報酬，取每根 K 線可用的最新值。"""
    s = s.dropna().sort_index()
    mom = (s / s.shift(lookback) - 1).dropna()
    cut = _external_cutoffs(b)
    out = np.full(len(cut), np.nan)
    ok = ~cut.isna()
    if len(mom) and ok.any():
        out[ok] = mom.asof(cut[ok]).values
    return out


def twd_flow(b, fx: pd.Series, lookback=20, side="ls"):
    """H14：過去 lookback 日台幣升值（USD/TWD 下跌）→ 做多；貶值 → 做空（只做多版空手）。時點已在 cutoff 處理，不再 shift。"""
    u = pd.Series(-np.sign(_external_momentum(b, fx, lookback)), index=b.index).fillna(0.0)
    if side == "long":
        u = u.clip(lower=0)
    return u


def nq_trend(b, nq: pd.DataFrame, lookback=60, side="ls"):
    """H15：NQ 過去 lookback 日報酬 > 0 → 台指做多；< 0 → 做空（只做多版空手）。"""
    u = pd.Series(np.sign(_external_momentum(b, nq["close"], lookback)), index=b.index).fillna(0.0)
    if side == "long":
        u = u.clip(lower=0)
    return u


STRATEGIES["twd_flow"] = ("daily", twd_flow)
STRATEGIES["nq_trend"] = ("daily", nq_trend)
PARAM_GRIDS["twd_flow"] = [dict(lookback=l, side=s) for l in (10, 20, 60, 120) for s in ("ls", "long")]
PARAM_GRIDS["nq_trend"] = [dict(lookback=l, side=s) for l in (20, 60, 120) for s in ("ls", "long")]
NEEDS.update({"twd_flow": "fx", "nq_trend": "nq"})
TX_ONLY |= {"twd_flow", "nq_trend"}


# ---------------------------------------------------------------- H16、H17（2026-12-28 事先登記）：美股隱含波動率 → 台指，只用於台指
# vix：以美國日期為索引的 DataFrame，欄位 vix、vix3m（日收盤）
def _asof_by_trade_date(b, s: pd.Series) -> np.ndarray:
    """外部序列 s 在每根 K 線所屬交易日 D 可用的最新值：只用日期 ≤ P − 1 個日曆日（P = 數據裡的前一個交易日）。
    與 _external_cutoffs 相同，但 session K 同一天的夜盤、日盤共用同一個 P。"""
    s = s.dropna().sort_index()
    d = _trading_dates(b)
    u = pd.DatetimeIndex(d.unique())
    cut = pd.DatetimeIndex(pd.Series(u).shift(1) - pd.Timedelta(days=1))
    v = np.full(len(u), np.nan)
    ok = ~cut.isna()
    if len(s) and ok.any():
        v[ok] = s.asof(cut[ok]).values
    return pd.Series(v, index=u).reindex(d).values


def vix_term(b, vix: pd.DataFrame, thr=0.95, smooth=1, side="ls"):
    """H16：VIX/VIX3M（smooth 日平均）< thr（期限結構正常）→ 做多；否則做空（只做多版空手）。時點已在 as-of 處理，不再 shift。"""
    x = _asof_by_trade_date(b, (vix["vix"] / vix["vix3m"]).dropna().rolling(smooth).mean())
    u = pd.Series(np.where(np.isnan(x), 0.0, np.where(x < thr, 1.0, -1.0)), index=b.index)
    if side == "long":
        u = u.clip(lower=0)
    return u


def night_vix(b, vix: pd.DataFrame, q=0.5, window=250):
    """H17：VIX 高於過去 window 日（含當日）的 q 分位 → 只在當晚夜盤持有多單。"""
    v = vix["vix"].dropna()
    high = (v > v.rolling(window).quantile(q)).astype(float).where(v.rolling(window).count() >= window)
    x = _asof_by_trade_date(b, high)
    return pd.Series(np.nan_to_num(x), index=b.index) * _session_mask(b, "night")


STRATEGIES["vix_term"] = ("daily", vix_term)
STRATEGIES["night_vix"] = ("session", night_vix)
PARAM_GRIDS["vix_term"] = [dict(thr=t, smooth=m, side=s) for t in (0.90, 0.95, 1.00) for m in (1, 5) for s in ("ls", "long")]
PARAM_GRIDS["night_vix"] = [dict(q=q, window=w) for q in (0.33, 0.50, 0.67) for w in (120, 250)]
NEEDS.update({"vix_term": "vix", "night_vix": "vix"})
TX_ONLY |= {"vix_term", "night_vix"}
