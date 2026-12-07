"""回測引擎（K 線層級；適用日 K、session K、自備分 K）。

時序約定（防前視）：
  pos[t] = 第 t 根 K 線「開盤到收盤」持有的口數，只能用第 t−1 根收盤（含）以前的資訊決定。
  部位變動在第 t 根開盤成交；前一根收盤到這根開盤的跳空歸屬於舊部位 pos[t−1]。
  點數損益 pnl[t] = pos[t−1]·(open[t] − close[t−1]) + pos[t]·(close[t] − open[t])

價格為後復權（換月沒有假跳空）；換月當根若續抱，視為平舊倉＋開新倉，多扣兩次單邊成本。
交易稅、契約價值用原始價格（raw_open / raw_close）。

漲跌停鎖定（bars 有 limit_up / limit_dn 原始價格欄位時啟用）：
  開盤價已在漲停 → 買單（加多、空單回補）無法成交；開盤價已在跌停 → 賣單（加空、多單平倉）無法成交。
  被擋下的部位變動延到下一根「能成交」的 K 線開盤（期間沿用舊部位），不假設能在漲跌停價買到／賣到。

持倉成本（bars 有 funding 欄位時，例如加密貨幣永續的資金費率）：
  每根 K 扣 pos × 原始開盤價 × 每點價值 × funding；多單付正費率、空單收正費率。計入 cost。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .specs import Spec, cost_per_side


def size_contracts(units: pd.Series, bars: pd.DataFrame, spec: Spec, capital: float, leverage: float = 1.0,
                   mode: str = "notional", target_vol: float = 0.15, vol_window: int = 20) -> pd.Series:
    """把方向訊號（−1~1）換成口數；只用前一根的價格與波動（units 本身已是 t−1 決定）。
      notional：口數 = 資金 × 槓桿 ÷ 契約價值
      vol     ：口數 = 資金 × 目標年化波動 ÷（年化點數波動 × 每點價值）
    """
    px = bars["raw_close"].shift(1)
    if mode == "notional":
        n = capital * leverage / (px * spec.point_value)
    elif mode == "vol":
        ppy = _bars_per_year(bars)
        pt_vol = bars["close"].diff().rolling(vol_window, min_periods=vol_window // 2).std().shift(1) * np.sqrt(ppy)
        n = capital * target_vol / (pt_vol * spec.point_value)
        n = n.clip(upper=capital * 3 / (px * spec.point_value))          # 槓桿上限 3 倍
    else:
        raise ValueError(mode)
    return (units.fillna(0) * n.fillna(0)).apply(np.trunc).astype(int)


def _bars_per_year(bars: pd.DataFrame) -> float:
    if "date" in bars.columns:
        d = pd.to_datetime(bars["date"])
        days = d.nunique()
        yrs = (d.max() - d.min()).days / 365.25
        return len(bars) / max(yrs, 1e-9) if yrs > 0 else 252 * len(bars) / max(days, 1)
    idx = pd.to_datetime(bars.index)
    yrs = (idx.max() - idx.min()).days / 365.25
    return len(bars) / max(yrs, 1e-9)


def limit_locks(bars: pd.DataFrame, spec: Spec) -> tuple[np.ndarray, np.ndarray]:
    """每根 K 開盤是否鎖在漲停／跌停（原始價格，容許半個跳動點誤差）。沒有限制欄位時全為 False。"""
    n = len(bars)
    if "limit_up" not in bars or "raw_open" not in bars:
        return np.zeros(n, bool), np.zeros(n, bool)
    ro = bars["raw_open"].values.astype(float)
    up = bars["limit_up"].values.astype(float)
    dn = bars["limit_dn"].values.astype(float)
    tol = spec.tick / 2
    with np.errstate(invalid="ignore"):
        lu = np.isfinite(up) & (ro >= up - tol)
        ld = np.isfinite(dn) & (ro <= dn + tol)
    return lu, ld


def apply_limit_lock(target: np.ndarray, lock_up: np.ndarray, lock_dn: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """依序執行：想買但開盤漲停、或想賣但開盤跌停 → 該根維持前一根部位。回傳（實際部位, 受阻旗標）。"""
    act = target.copy()
    blocked = np.zeros(len(target), bool)
    prev = 0
    for t in range(len(target)):
        want = target[t]
        if (want > prev and lock_up[t]) or (want < prev and lock_dn[t]):
            act[t] = prev
            blocked[t] = True
        prev = act[t]
    return act, blocked


def run(bars: pd.DataFrame, pos: pd.Series, spec: Spec, capital: float, with_trades: bool = True,
        cost_mult: float = 1.0, limit_lock: bool = True) -> dict:
    """回傳 equity（逐根）、daily（逐日）、trades（逐筆）、limit_blocked（被漲跌停擋下的 K 線）。"""
    o, c = bars["open"].values, bars["close"].values
    hi, lo = bars["high"].values, bars["low"].values
    raw_o = bars["raw_open"].values if "raw_open" in bars else bars["raw_close"].shift(1).fillna(bars["raw_close"]).values
    roll = bars["roll"].values.astype(bool) if "roll" in bars else np.zeros(len(bars), bool)
    p = pos.reindex(bars.index).fillna(0).astype(int).values
    blocked = np.zeros(len(p), bool)
    if limit_lock:
        lu, ld = limit_locks(bars, spec)
        if lu.any() or ld.any():
            p, blocked = apply_limit_lock(p, lu, ld)
    pp = np.r_[0, p[:-1]]
    f = bars["adj_factor"].values if "adj_factor" in bars else np.ones(len(bars))   # 調整後點數 → 實際點數
    gap = np.r_[0.0, o[1:] - c[:-1]] * f
    pts = pp * gap + p * (c - o) * f
    trade_qty = np.abs(p - pp)
    roll_qty = np.where(roll & (np.sign(p) == np.sign(pp)), np.minimum(np.abs(p), np.abs(pp)), 0)
    unit_cost = cost_mult * (spec.commission + spec.slippage_ticks * spec.tick * spec.point_value
                             + spec.tax_rate * raw_o * spec.point_value)              # 同 specs.cost_per_side（向量化）
    cost = (trade_qty + 2 * roll_qty) * unit_cost
    if "funding" in bars:
        cost = cost + p * raw_o * spec.point_value * bars["funding"].fillna(0).values * cost_mult
    money = pts * spec.point_value - cost
    eq = pd.DataFrame({"pos": p, "target": pos.reindex(bars.index).fillna(0).astype(int).values,
                       "limit_blocked": blocked, "pnl_points": pts, "gross": pts * spec.point_value, "cost": cost,
                       "pnl": money, "equity": capital + np.cumsum(money)}, index=bars.index.rename(None))
    if "date" in bars.columns:
        eq["date"] = pd.to_datetime(bars["date"].values)
        daily = eq.groupby("date").agg(pnl=("pnl", "sum"), gross=("gross", "sum"), cost=("cost", "sum"),
                                       equity=("equity", "last"), pos=("pos", "last"))
    else:
        daily = eq.groupby(pd.to_datetime(bars.index).normalize()).agg(
            pnl=("pnl", "sum"), gross=("gross", "sum"), cost=("cost", "sum"), equity=("equity", "last"), pos=("pos", "last"))
    daily["ret"] = daily["pnl"] / capital                                 # 以初始資金計（不複利）
    parts = {"intra": p * (c - o) * f, "gap": gap, "unit_cost": unit_cost, "roll_qty": roll_qty, "f": f}
    trades = _trades(bars, p, parts, hi, lo, spec) if with_trades else pd.DataFrame()
    return {"equity": eq, "daily": daily, "trades": trades, "capital": capital, "limit_blocked": int(blocked.sum())}


def _label(bars: pd.DataFrame, i: int) -> str:
    if "date" in bars.columns:
        s = bars["session"].iloc[i] if "session" in bars.columns else ""
        return f"{pd.Timestamp(bars['date'].iloc[i]).date()}{' ' + s if s else ''}"
    return str(pd.Timestamp(bars.index[i]))


def _trades(bars, p, parts, hi, lo, spec) -> pd.DataFrame:
    """同方向連續持倉視為一筆交易；進場 = 第一根開盤，出場 = 部位歸零或反向那根的開盤。
    反手時精確拆分：出場那根開盤前的跳空與平倉成本歸舊交易，開新倉成本歸新交易。"""
    intra, gap, uc, rq = parts["intra"], parts["gap"], parts["unit_cost"], parts["roll_qty"]
    pv = spec.point_value
    rows, n = [], len(p)
    o = bars["open"].values
    raw_o = bars["raw_open"].values if "raw_open" in bars else bars["raw_close"].values
    raw_c = bars["raw_close"].values
    i = 0
    while i < n:
        if p[i] == 0:
            i += 1
            continue
        s = np.sign(p[i])
        j = i
        while j + 1 < n and np.sign(p[j + 1]) == s:
            j += 1
        closed = j + 1 < n
        exit_px = raw_o[j + 1] if closed else raw_c[j]
        exit_raw = raw_o[j + 1] if closed else raw_c[j]
        seg = slice(i, j + 1)
        gross = intra[seg].sum() + (p[i:j] * gap[i + 1:j + 1]).sum() + (p[j] * gap[j + 1] if closed else 0.0)
        tcost = abs(p[i]) * uc[i] + sum(uc[k] * (abs(p[k] - p[k - 1]) + 2 * rq[k]) for k in range(i + 1, j + 1)) \
            + (abs(p[j]) * uc[j + 1] if closed else 0.0)
        pnl = gross * pv - tcost
        fi = parts["f"][i]
        mfe = ((hi[seg].max() - o[i]) if s > 0 else (o[i] - lo[seg].min())) * fi
        mae = ((lo[seg].min() - o[i]) if s > 0 else (o[i] - hi[seg].max())) * fi
        rows.append({"side": "多" if s > 0 else "空", "entry": _label(bars, i), "exit": _label(bars, j + 1) if closed else "持倉中",
                     "entry_i": i, "exit_i": j + 1 if closed else j, "qty": int(abs(p[i])), "max_qty": int(np.abs(p[seg]).max()),
                     "entry_price": float(raw_o[i]), "exit_price": float(exit_raw), "bars": j - i + 1,
                     "points": float(s * (exit_px - raw_o[i])), "pnl": float(pnl),
                     "cost": float(tcost),
                     "mfe_points": float(mfe), "mae_points": float(mae)})
        i = j + 1
    return pd.DataFrame(rows)


def metrics(res: dict, start=None, end=None) -> dict:
    d = res["daily"]
    if start is not None:
        d = d[d.index >= pd.Timestamp(start)]
    if end is not None:
        d = d[d.index <= pd.Timestamp(end)]
    t = res["trades"]
    if len(t) == 0:
        t = pd.DataFrame(columns=["pnl", "bars", "entry_i"])
    if len(t) and len(d):
        idx_dates = res["equity"]["date"] if "date" in res["equity"] else pd.to_datetime(res["equity"].index).normalize()
        ed = pd.to_datetime(idx_dates.iloc[t["entry_i"].clip(upper=len(idx_dates) - 1)].values)
        t = t[(ed >= d.index.min()) & (ed <= d.index.max())]
    r = d["ret"]
    if len(r) < 5 or r.std() == 0:
        return {"天數": len(r), "交易數": len(t)}
    yrs = (d.index.max() - d.index.min()).days / 365.25
    ppy = len(r) / max(yrs, 1e-9)
    cum = r.cumsum()
    dd = cum - cum.cummax()
    wins, losses = t[t["pnl"] > 0]["pnl"], t[t["pnl"] <= 0]["pnl"]
    return {
        "年化報酬": r.mean() * ppy, "年化波動": r.std() * np.sqrt(ppy),
        "Sharpe": r.mean() / r.std() * np.sqrt(ppy),
        "Sortino": r.mean() / r[r < 0].std() * np.sqrt(ppy) if (r < 0).sum() > 2 else np.nan,
        "最大回撤": dd.min(), "Calmar": r.mean() * ppy / abs(dd.min()) if dd.min() < 0 else np.nan,
        "總報酬": cum.iloc[-1], "交易數": len(t), "勝率": (t["pnl"] > 0).mean() if len(t) else np.nan,
        "獲利因子": wins.sum() / abs(losses.sum()) if len(losses) and losses.sum() != 0 else np.nan,
        "平均獲利": wins.mean() if len(wins) else np.nan, "平均虧損": losses.mean() if len(losses) else np.nan,
        "平均持有根數": t["bars"].mean() if len(t) else np.nan,
        "持倉時間比例": (d["pos"] != 0).mean(), "成本佔毛利": d["cost"].sum() / d["gross"].sum() if d["gross"].sum() > 0 else np.nan,
        "年數": yrs, "天數": len(r),
        "漲跌停受阻": int(res["equity"]["limit_blocked"].sum()) if "limit_blocked" in res["equity"] else 0,
    }
