"""真實交易成本數據收集與分析（與策略無關的新數據，不影響鎖箱期）。

收集（`python main.py snapshot`）：
  對 24h 成交額 ≥ 門檻的 USDT 交易對抓 order book（現貨與永續），每次抓 n_rounds 輪，計算：
    - 半價差（bps）
    - 中價上下 10 / 25 / 50 bps 內的掛單深度（USDT）
    - 市價單 1 萬 / 5 萬 / 15 萬 USDT 吃單的滑價（bps，相對中價，含半價差）
  存成 costdata/YYYY/MM/DD/HHMMSS_{spot|perp}.csv.gz；連線失敗的端點記入 costdata/log.csv。

分析（`python main.py costs`）：
  把實測滑價與回測成本模型（半價差 half_spread_bps + 衝擊 impact_coef·√(交易額/ADV)）比較，
  依流動性分組與交易規模，回答「回測成本假設偏樂觀還是偏保守」。手續費是已知的，不在比較範圍。
"""
from __future__ import annotations

import glob
import logging
import os
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import requests

from .config import Config
from .data import STABLES, COMMODITY, LEVERAGED_SUFFIX

log = logging.getLogger(__name__)

SPOT_BASES = ["https://data-api.binance.vision", "https://api.binance.com"]
PERP_BASES = ["https://fapi.binance.com"]
SIZES = (10_000, 50_000, 150_000)
DEPTH_BPS = (10, 25, 50)


# =====================================================================
# 純計算（可測試）
# =====================================================================
def book_metrics(bids: list, asks: list, sizes=SIZES, depth_bps=DEPTH_BPS) -> dict:
    """bids/asks：[[price, qty], ...]，bids 由高到低、asks 由低到高。"""
    b = np.asarray(bids, dtype=float).reshape(-1, 2)
    a = np.asarray(asks, dtype=float).reshape(-1, 2)
    if not len(b) or not len(a) or b[0, 0] <= 0 or a[0, 0] <= b[0, 0]:
        return {"valid": False}
    mid = (a[0, 0] + b[0, 0]) / 2
    out = {"valid": True, "mid": mid, "bid": b[0, 0], "ask": a[0, 0],
           "half_spread_bps": (a[0, 0] - b[0, 0]) / 2 / mid * 1e4,
           "book_usdt_bid": float((b[:, 0] * b[:, 1]).sum()), "book_usdt_ask": float((a[:, 0] * a[:, 1]).sum())}
    for k in depth_bps:
        out[f"depth_bid_{k}bps"] = float((b[:, 0] * b[:, 1])[b[:, 0] >= mid * (1 - k / 1e4)].sum())
        out[f"depth_ask_{k}bps"] = float((a[:, 0] * a[:, 1])[a[:, 0] <= mid * (1 + k / 1e4)].sum())
    for s in sizes:
        out[f"slip_buy_{s // 1000}k_bps"] = _walk(a, s, mid, side=1)
        out[f"slip_sell_{s // 1000}k_bps"] = _walk(b, s, mid, side=-1)
    return out


def _walk(levels: np.ndarray, notional: float, mid: float, side: int) -> float:
    """以名目金額 notional 吃單的平均成交價相對中價的成本（bps）；簿子不夠深則回傳 NaN。"""
    val = levels[:, 0] * levels[:, 1]
    cum = np.cumsum(val)
    if cum[-1] < notional:
        return np.nan
    i = int(np.searchsorted(cum, notional))
    prev = cum[i - 1] if i else 0.0
    qty = levels[:i, 1].sum() + (notional - prev) / levels[i, 0]
    avg = notional / qty
    return float(side * (avg - mid) / mid * 1e4)


def model_cost_bps(notional: float, adv: float, cfg: Config) -> float:
    """回測成本模型的單邊成本（不含手續費）：半價差 + 衝擊。"""
    return cfg.half_spread_bps + cfg.impact_coef * np.sqrt(notional / max(adv, 1e5)) * 1e4


# =====================================================================
# 收集
# =====================================================================
class _Client:
    def __init__(self, bases: list[str], name: str):
        self.bases, self.name = bases, name
        self.base = None
        self.errors: list[str] = []
        self.s = requests.Session()

    def get(self, path: str, params: dict | None = None):
        order = [self.base] if self.base else self.bases
        for base in order:
            for i in range(3):
                try:
                    r = self.s.get(base + path, params=params, timeout=10)
                    if r.status_code in (418, 429):
                        time.sleep(int(r.headers.get("Retry-After", 2 ** i)))
                        continue
                    if r.status_code in (403, 451):        # 地區封鎖：換下一個端點
                        self.errors.append(f"{base} HTTP {r.status_code}")
                        break
                    r.raise_for_status()
                    self.base = base
                    return r.json()
                except requests.RequestException as e:
                    if i == 2:
                        self.errors.append(f"{base} {type(e).__name__}")
                    time.sleep(1 + i)
        return None


def _eligible(sym: str, quote: str) -> bool:
    if not sym.endswith(quote):
        return False
    b = sym[: -len(quote)]
    for pre in ("1000000", "1000", "1M"):
        if b.startswith(pre) and len(b) > len(pre):
            b = b[len(pre):]
    return b not in (STABLES | COMMODITY) and not b.endswith(LEVERAGED_SUFFIX)


def _collect_market(cl: _Client, market: str, cfg: Config, max_symbols: int, n_rounds: int, gap: float) -> pd.DataFrame:
    tpath, dpath = ("/api/v3/ticker/24hr", "/api/v3/depth") if market == "spot" else ("/fapi/v1/ticker/24hr", "/fapi/v1/depth")
    tick = cl.get(tpath)
    if not tick:
        return pd.DataFrame()
    vol = {t["symbol"]: float(t["quoteVolume"]) for t in tick if _eligible(t["symbol"], cfg.quote)}
    syms = [s for s, v in sorted(vol.items(), key=lambda x: -x[1]) if v >= cfg.min_dollar_vol][:max_symbols]
    rows = []
    for rnd in range(n_rounds):
        ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
        for s in syms:
            d = cl.get(dpath, {"symbol": s, "limit": 100})
            if not d or "bids" not in d:
                continue
            m = book_metrics(d["bids"], d["asks"])
            if m.get("valid"):
                rows.append({"ts_utc": ts, "round": rnd, "market": market, "symbol": s, "quote_vol_24h": vol[s], **m})
            time.sleep(0.05)
        if rnd < n_rounds - 1:
            time.sleep(gap)
    return pd.DataFrame(rows).drop(columns="valid", errors="ignore")


def snapshot(cfg: Config, out_dir: str = "costdata", max_symbols: int = 150, n_rounds: int = 3, gap: float = 20.0):
    now = datetime.now(timezone.utc)
    day_dir = os.path.join(out_dir, now.strftime("%Y/%m/%d"))
    os.makedirs(day_dir, exist_ok=True)
    logs = []
    for market, bases in (("spot", SPOT_BASES), ("perp", PERP_BASES)):
        cl = _Client(bases, market)
        df = _collect_market(cl, market, cfg, max_symbols, n_rounds, gap)
        path = os.path.join(day_dir, f"{now:%H%M%S}_{market}.csv.gz")
        if len(df):
            df.to_csv(path, index=False, compression="gzip")
        logs.append({"run_at_utc": now.isoformat(timespec="seconds"), "market": market,
                     "endpoint": cl.base or "-", "rows": len(df), "symbols": df["symbol"].nunique() if len(df) else 0,
                     "errors": "; ".join(sorted(set(cl.errors)))[:500]})
        print(f"{market}: {len(df)} 筆（{logs[-1]['symbols']} 個交易對），端點 {cl.base or '全部失敗'}"
              + (f"；錯誤：{logs[-1]['errors']}" if cl.errors else ""))
    lp = os.path.join(out_dir, "log.csv")
    pd.DataFrame(logs).to_csv(lp, mode="a", header=not os.path.exists(lp), index=False)
    return logs


# =====================================================================
# 分析
# =====================================================================
def load(out_dir: str = "costdata") -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(out_dir, "*", "*", "*", "*.csv.gz")))
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True) if files else pd.DataFrame()


def analyze(cfg: Config, out_dir: str = "costdata") -> pd.DataFrame | None:
    df = load(out_dir)
    if df.empty:
        print("還沒有成本數據：請先執行 python main.py snapshot（或等排程累積）")
        return None
    df["liq"] = df.groupby(["ts_utc", "market"])["quote_vol_24h"].transform(
        lambda v: pd.qcut(v.rank(method="first"), 3, labels=["低流動性", "中流動性", "高流動性"]))
    rows = []
    for (mkt, liq), g in df.groupby(["market", "liq"], observed=True):
        row = {"市場": mkt, "流動性": liq, "交易對": g["symbol"].nunique(), "快照數": g["ts_utc"].nunique(),
               "半價差中位(bps)": g["half_spread_bps"].median(), "模型半價差(bps)": cfg.half_spread_bps}
        for s in SIZES:
            k = f"{s // 1000}k"
            meas = g[[f"slip_buy_{k}_bps", f"slip_sell_{k}_bps"]].mean(axis=1)
            model = g["quote_vol_24h"].map(lambda v: model_cost_bps(s, v, cfg))
            row[f"{k} 實測(bps)"] = meas.median()
            row[f"{k} 模型(bps)"] = model.median()
            row[f"{k} 實測/模型"] = (meas / model).median()
            row[f"{k} 簿深不足比例"] = meas.isna().mean()
        rows.append(row)
    tab = pd.DataFrame(rows)
    days = df["ts_utc"].str[:10].nunique()
    md = f"""# 真實交易成本 vs 回測模型

- 數據：{days} 天、{df['ts_utc'].nunique()} 次快照、{df['symbol'].nunique()} 個交易對（{', '.join(sorted(df['market'].unique()))}）
- 模型單邊成本（不含手續費）= 半價差 {cfg.half_spread_bps} bps + {cfg.impact_coef}·√(交易額 / 24h 成交額)
- 實測 = 以 order book 吃單的平均成交價相對中價（買賣平均）；「實測/模型」> 1 表示回測低估成本
- 快照只看前 100 檔掛單，大額訂單在小幣上可能吃穿（簿深不足）；冰山單與隱藏流動性看不到

{tab.to_markdown(index=False, floatfmt='.2f')}
"""
    os.makedirs(cfg.out_dir, exist_ok=True)
    with open(os.path.join(cfg.out_dir, "costs.md"), "w") as fh:
        fh.write(md)
    print(md)
    return tab
