"""因子庫：每個因子在第 t 根的值只用第 t 根收盤（含）以前的資訊；評估時對下一根報酬算時間序列 IC。"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .strategies import _rsi

FORMULAS = {
    "mom_5": "close / close[5] − 1", "mom_20": "close / close[20] − 1", "mom_60": "close / close[60] − 1",
    "ma_dist_20": "close / MA20 − 1", "ma_dist_120": "close / MA120 − 1",
    "rsi_2": "RSI(2)", "rsi_14": "RSI(14)", "z_20": "(close − MA20) / std20",
    "atr_pct_14": "ATR(14) / close", "range_pos_20": "(close − 20日低) / (20日高 − 20日低)",
    "vol_ratio": "volume / MA20(volume)", "ret_1": "前一根報酬", "dow": "星期幾（週一=0）",
    "expiry_week": "是否為結算週（第三個週三所在週）", "nq_ret_prev": "美國前一交易日 NQ 報酬",
}


def compute(b: pd.DataFrame, nq: pd.DataFrame | None = None) -> pd.DataFrame:
    c, h, l = b["close"], b["high"], b["low"]
    f = pd.DataFrame(index=b.index)
    for n in (5, 20, 60):
        f[f"mom_{n}"] = c / c.shift(n) - 1
    f["ma_dist_20"], f["ma_dist_120"] = c / c.rolling(20).mean() - 1, c / c.rolling(120).mean() - 1
    f["rsi_2"], f["rsi_14"] = _rsi(c, 2), _rsi(c, 14)
    f["z_20"] = (c - c.rolling(20).mean()) / c.rolling(20).std()
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    f["atr_pct_14"] = tr.rolling(14).mean() / c
    f["range_pos_20"] = (c - l.rolling(20).min()) / (h.rolling(20).max() - l.rolling(20).min())
    if "volume" in b:
        f["vol_ratio"] = b["volume"] / b["volume"].rolling(20).mean()
    f["ret_1"] = c.pct_change()
    idx = pd.to_datetime(b.index)
    f["dow"] = idx.dayofweek
    third_wed = idx.to_period("M").to_timestamp() + pd.offsets.WeekOfMonth(week=2, weekday=2)
    f["expiry_week"] = ((idx >= third_wed - pd.Timedelta(days=2)) & (idx <= third_wed)).astype(float)
    if nq is not None:
        r = nq["close"].pct_change()
        full = r.reindex(pd.date_range(r.index.min(), idx.max())).ffill()
        # 台指 D 日收盤（13:45）時，美國日期 D 的 NQ 還沒收盤 → 只能用美國日期 D−1（含）以前的收盤
        f["nq_ret_prev"] = full.reindex(idx - pd.Timedelta(days=1)).values
    return f


def evaluate(f: pd.DataFrame, b: pd.DataFrame, split: str) -> pd.DataFrame:
    """時間序列 IC：因子值 vs 下一根報酬（Spearman）；另算方向命中率與五分位報酬差（年化）。"""
    fwd = b["close"].pct_change().shift(-1)
    sp = pd.Timestamp(split)
    idx = pd.to_datetime(f.index)
    rows = {}
    for k in f.columns:
        x = pd.DataFrame({"f": f[k], "y": fwd}).dropna()
        xi = pd.to_datetime(x.index)
        row = {"公式": FORMULAS.get(k, "")}
        for tag, m in (("IS", xi < sp), ("OOS", xi >= sp)):
            s = x[m]
            if len(s) < 50:
                continue
            ic = s["f"].rank().corr(s["y"].rank())
            n = len(s)
            row[f"{tag} IC"] = ic
            row[f"{tag} t值"] = ic * np.sqrt(max(n - 2, 1)) / np.sqrt(max(1 - ic ** 2, 1e-9))
            if s["f"].nunique() > 5:
                q = pd.qcut(s["f"].rank(method="first"), 5, labels=False)
                spread = s["y"].groupby(q).mean()
                row[f"{tag} 五分位價差(年化)"] = (spread.iloc[-1] - spread.iloc[0]) * 252
        rows[k] = row
    return pd.DataFrame(rows).T


def evaluate_chips(chipf: pd.DataFrame, sb: pd.DataFrame, split: str, formulas: dict) -> pd.DataFrame:
    """籌碼因子第 D 列 = D 日日盤開盤前已知 → 對照 D 日日盤報酬（開盤→收盤）。"""
    day = sb[sb["session"] == "day"]
    y = pd.Series((day["close"] / day["open"] - 1).values, index=pd.to_datetime(day["date"]).values)
    sp = pd.Timestamp(split)
    rows = {}
    for k in chipf.columns:
        x = pd.DataFrame({"f": chipf[k], "y": y}).dropna()
        row = {"公式": formulas.get(k, ""), "樣本數": len(x), "起始": str(x.index.min().date()) if len(x) else ""}
        for tag, m in (("IS", x.index < sp), ("OOS", x.index >= sp)):
            s = x[m]
            if len(s) < 50:
                continue
            ic = s["f"].rank().corr(s["y"].rank())
            row[f"{tag} IC"] = ic
            row[f"{tag} t值"] = ic * np.sqrt(max(len(s) - 2, 1)) / np.sqrt(max(1 - ic ** 2, 1e-9))
        rows[k] = row
    return pd.DataFrame(rows).T


def correlation(price_f: pd.DataFrame, chip_f: pd.DataFrame | None = None, thresh: float = 0.6) -> dict:
    """因子間 Spearman 相關。價格因子第 D 列是 D 日收盤後才知道 → 往後挪一天，與「D 日開盤前已知」的籌碼因子對齊。
    回傳矩陣、|ρ| ≥ thresh 連成的群組、有效獨立因子數（特徵值參與率）。只看因子彼此，不看報酬。"""
    F = price_f.shift(1).drop(columns=[c for c in ("dow", "expiry_week") if c in price_f], errors="ignore")
    if chip_f is not None:
        F = F.join(chip_f, how="inner")
    C = F.corr(method="spearman", min_periods=250)
    ev = np.linalg.eigvalsh(C.fillna(0).values)[::-1]
    grp = {f: {f} for f in C.columns}
    for i, a in enumerate(C.index):
        for b in C.columns[i + 1:]:
            if abs(C.loc[a, b]) >= thresh:
                u = grp[a] | grp[b]
                for x in u:
                    grp[x] = u
    clusters = sorted({frozenset(v) for v in grp.values()}, key=len, reverse=True)
    return {"factors": list(C.columns), "matrix": C.round(3).values.tolist(), "threshold": thresh,
            "clusters": [sorted(c) for c in clusters if len(c) > 1],
            "independent": sorted(f for c in clusters if len(c) == 1 for f in c),
            "effective_n": float(ev.sum() ** 2 / (ev ** 2).sum()), "n": int(len(ev)), "days": int(len(F))}
