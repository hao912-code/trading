"""下單 API 串接：Binance USDⓈ-M 永續（HMAC-SHA256 簽名）。

預設 dry_run=True 且指向測試網；要真實下單需明確傳 --live 並設定環境變數
BINANCE_API_KEY / BINANCE_API_SECRET。
"""
from __future__ import annotations

import hashlib
import hmac
import logging
import math
import os
import time
from urllib.parse import urlencode

import pandas as pd
import requests

log = logging.getLogger(__name__)
TESTNET = "https://testnet.binancefuture.com"
MAINNET = "https://fapi.binance.com"


class FuturesTrader:
    def __init__(self, live: bool = False, dry_run: bool = True):
        self.base = MAINNET if live else TESTNET
        self.dry_run = dry_run
        self.key = os.environ.get("BINANCE_API_KEY", "")
        self.secret = os.environ.get("BINANCE_API_SECRET", "").encode()
        self.s = requests.Session()
        self.s.headers["X-MBX-APIKEY"] = self.key
        self._filters = None

    def _signed(self, method: str, path: str, params: dict):
        params = {**params, "timestamp": int(time.time() * 1000), "recvWindow": 5000}
        q = urlencode(params)
        sig = hmac.new(self.secret, q.encode(), hashlib.sha256).hexdigest()
        r = self.s.request(method, f"{self.base}{path}?{q}&signature={sig}", timeout=10)
        r.raise_for_status()
        return r.json()

    def filters(self) -> dict:
        if self._filters is None:
            info = self.s.get(f"{self.base}/fapi/v1/exchangeInfo", timeout=10).json()
            self._filters = {}
            for s in info["symbols"]:
                f = {x["filterType"]: x for x in s["filters"]}
                self._filters[s["symbol"]] = dict(step=float(f["LOT_SIZE"]["stepSize"]),
                                                  min_notional=float(f.get("MIN_NOTIONAL", {}).get("notional", 5)))
        return self._filters

    def equity_and_positions(self) -> tuple[float, pd.Series]:
        acc = self._signed("GET", "/fapi/v2/account", {})
        pos = {p["symbol"]: float(p["positionAmt"]) for p in acc["positions"] if float(p["positionAmt"]) != 0}
        return float(acc["totalMarginBalance"]), pd.Series(pos, dtype=float)

    def rebalance(self, target_w: pd.Series, prices: pd.Series, equity: float,
                  current_qty: pd.Series | None = None, min_trade_frac: float = 0.005) -> pd.DataFrame:
        """目標權重 → 目標張數 → 差額市價單。小於 min_trade_frac*equity 的調整略過以省成本。"""
        current_qty = current_qty if current_qty is not None else pd.Series(dtype=float)
        flt = self.filters() if not self.dry_run or self.key else {}
        syms = sorted(set(target_w.index[target_w != 0]) | set(current_qty.index))
        orders = []
        for s in syms:
            px = float(prices.get(s, float("nan")))
            if not px or math.isnan(px):
                continue
            tgt_qty = target_w.get(s, 0.0) * equity / px
            delta = tgt_qty - current_qty.get(s, 0.0)
            step = flt.get(s, {}).get("step", 0.0)
            if step:
                delta = math.copysign(math.floor(abs(delta) / step) * step, delta)
            if abs(delta * px) < max(min_trade_frac * equity, flt.get(s, {}).get("min_notional", 5)):
                continue
            o = dict(symbol=s, side="BUY" if delta > 0 else "SELL", quantity=round(abs(delta), 8),
                     notional=round(abs(delta * px), 2), target_w=round(target_w.get(s, 0.0), 4))
            if not self.dry_run:
                res = self._signed("POST", "/fapi/v1/order",
                                   dict(symbol=s, side=o["side"], type="MARKET", quantity=o["quantity"]))
                o["orderId"] = res.get("orderId")
            orders.append(o)
        df = pd.DataFrame(orders)
        log.info("%s %d orders", "DRY-RUN" if self.dry_run else "SENT", len(df))
        return df
