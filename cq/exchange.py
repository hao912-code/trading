"""交易所連線層：Binance 現貨 / USDⓈ-M 永續（HMAC-SHA256 簽名）＋ 模擬交易所。

所有連線類別實作同一組介面（ExchangeAPI），執行邏輯（execution.py）不需要知道對面是真的還是模擬的。
預設連測試網；正式網需同時給 --live 與環境變數 CQ_LIVE_CONFIRM=yes。
金鑰只從環境變數讀：BINANCE_API_KEY / BINANCE_API_SECRET（測試網與正式網請用不同的金鑰）。
"""
from __future__ import annotations

import hashlib
import hmac
import logging
import math
import os
import time
from dataclasses import dataclass, field
from urllib.parse import urlencode

import requests

log = logging.getLogger(__name__)

URLS = {
    ("perp", False): "https://testnet.binancefuture.com",
    ("perp", True): "https://fapi.binance.com",
    ("spot", False): "https://testnet.binance.vision",
    ("spot", True): "https://api.binance.com",
}


class ExchangeError(Exception):
    def __init__(self, msg: str, code: int | None = None, retriable: bool = False):
        super().__init__(msg)
        self.code, self.retriable = code, retriable


@dataclass
class SymbolRules:
    tick: float          # 價格最小跳動
    step: float          # 數量最小單位
    min_qty: float
    min_notional: float


@dataclass
class Order:
    symbol: str
    side: str            # BUY / SELL
    qty: float
    client_id: str
    price: float | None = None
    type: str = "LIMIT"  # LIMIT / MARKET
    tif: str = "GTC"     # GTC / IOC / GTX(post-only)
    reduce_only: bool = False
    status: str = "NEW"  # NEW / PARTIALLY_FILLED / FILLED / CANCELED / EXPIRED / REJECTED
    filled: float = 0.0
    avg_price: float = 0.0


class ExchangeAPI:
    venue: str = ""

    def rules(self) -> dict[str, SymbolRules]: ...
    def book(self, symbol: str) -> tuple[float, float]: ...              # (best bid, best ask)
    def place(self, o: Order) -> Order: ...
    def get(self, symbol: str, client_id: str) -> Order | None: ...
    def cancel(self, symbol: str, client_id: str) -> Order | None: ...
    def positions(self) -> dict[str, float]: ...                         # 永續：持倉張數；現貨：幣的數量
    def equity(self) -> float: ...
    def prepare(self, symbols: list[str], leverage: int) -> None: ...    # 永續：設槓桿與逐倉/全倉


# =====================================================================
# Binance
# =====================================================================
class _BinanceBase(ExchangeAPI):
    def __init__(self, live: bool = False, timeout: int = 10):
        if live and os.environ.get("CQ_LIVE_CONFIRM") != "yes":
            raise SystemExit("正式網下單需要同時設定環境變數 CQ_LIVE_CONFIRM=yes")
        self.live = live
        self.base = URLS[(self.venue, live)]
        pre = "BINANCE_SPOT_" if self.venue == "spot" else "BINANCE_"
        self.key = os.environ.get(pre + "API_KEY") or os.environ.get("BINANCE_API_KEY", "")
        self.secret = (os.environ.get(pre + "API_SECRET") or os.environ.get("BINANCE_API_SECRET", "")).encode()
        if not self.key or not self.secret:
            raise SystemExit(f"缺少 {pre}API_KEY / {pre}API_SECRET 環境變數")
        self.s = requests.Session()
        self.s.headers["X-MBX-APIKEY"] = self.key
        self.timeout = timeout
        self._rules: dict[str, SymbolRules] | None = None

    def _req(self, method: str, path: str, params: dict | None = None, signed: bool = False):
        params = dict(params or {})
        if signed:
            params.update(timestamp=int(time.time() * 1000), recvWindow=5000)
            q = urlencode(params)
            q += "&signature=" + hmac.new(self.secret, q.encode(), hashlib.sha256).hexdigest()
        else:
            q = urlencode(params)
        try:
            r = self.s.request(method, f"{self.base}{path}?{q}", timeout=self.timeout)
        except requests.RequestException as e:          # 網路錯誤：訂單可能已送出 → 由上層以 client_id 查詢
            raise ExchangeError(f"network: {e}", retriable=True) from e
        if r.status_code in (418, 429) or r.status_code >= 500:
            raise ExchangeError(f"HTTP {r.status_code}: {r.text[:200]}", r.status_code, retriable=True)
        data = r.json() if r.content else {}
        if r.status_code >= 400:
            raise ExchangeError(f"HTTP {r.status_code}: {data}", data.get("code") if isinstance(data, dict) else None)
        return data

    @staticmethod
    def _parse_rules(info: dict) -> dict[str, SymbolRules]:
        out = {}
        for s in info["symbols"]:
            if s.get("status") != "TRADING":
                continue
            f = {x["filterType"]: x for x in s["filters"]}
            mn = f.get("MIN_NOTIONAL") or f.get("NOTIONAL") or {}
            out[s["symbol"]] = SymbolRules(
                tick=float(f["PRICE_FILTER"]["tickSize"]), step=float(f["LOT_SIZE"]["stepSize"]),
                min_qty=float(f["LOT_SIZE"]["minQty"]),
                min_notional=float(mn.get("notional", mn.get("minNotional", 5.0))))
        return out

    def _to_order(self, d: dict, symbol: str) -> Order:
        filled = float(d.get("executedQty", 0))
        quote = float(d.get("cummulativeQuoteQty", d.get("cumQuote", 0)) or 0)
        avg = float(d.get("avgPrice", 0) or 0) or (quote / filled if filled else 0.0)
        return Order(symbol=symbol, side=d["side"], qty=float(d["origQty"]), client_id=d["clientOrderId"],
                     price=float(d.get("price", 0)) or None, type=d["type"], tif=d.get("timeInForce", "GTC"),
                     reduce_only=bool(d.get("reduceOnly", False)), status=d["status"], filled=filled, avg_price=avg)


class BinancePerp(_BinanceBase):
    venue = "perp"

    def rules(self):
        if self._rules is None:
            self._rules = self._parse_rules(self._req("GET", "/fapi/v1/exchangeInfo"))
        return self._rules

    def book(self, symbol):
        d = self._req("GET", "/fapi/v1/ticker/bookTicker", {"symbol": symbol})
        return float(d["bidPrice"]), float(d["askPrice"])

    def place(self, o):
        p = dict(symbol=o.symbol, side=o.side, type=o.type, quantity=f"{o.qty:.12g}", newClientOrderId=o.client_id)
        if o.type == "LIMIT":
            p.update(price=f"{o.price:.12g}", timeInForce=o.tif)
        if o.reduce_only:
            p["reduceOnly"] = "true"
        return self._to_order(self._req("POST", "/fapi/v1/order", p, signed=True), o.symbol)

    def get(self, symbol, client_id):
        try:
            return self._to_order(self._req("GET", "/fapi/v1/order", dict(symbol=symbol, origClientOrderId=client_id),
                                            signed=True), symbol)
        except ExchangeError as e:
            if e.code == -2013:                      # 查無此單
                return None
            raise

    def cancel(self, symbol, client_id):
        try:
            return self._to_order(self._req("DELETE", "/fapi/v1/order", dict(symbol=symbol, origClientOrderId=client_id),
                                            signed=True), symbol)
        except ExchangeError as e:
            if e.code in (-2011, -2013):             # 已成交或不存在
                return self.get(symbol, client_id)
            raise

    def positions(self):
        acc = self._req("GET", "/fapi/v2/account", signed=True)
        return {p["symbol"]: float(p["positionAmt"]) for p in acc["positions"] if float(p["positionAmt"]) != 0}

    def equity(self):
        return float(self._req("GET", "/fapi/v2/account", signed=True)["totalMarginBalance"])

    def prepare(self, symbols, leverage):
        for s in symbols:
            try:
                self._req("POST", "/fapi/v1/marginType", dict(symbol=s, marginType="CROSSED"), signed=True)
            except ExchangeError as e:
                if e.code != -4046:                  # 已經是該模式
                    raise
            self._req("POST", "/fapi/v1/leverage", dict(symbol=s, leverage=leverage), signed=True)


class BinanceSpot(_BinanceBase):
    """現貨：只用來持有「沒有永續合約」的多頭；不能放空。"""
    venue = "spot"

    def rules(self):
        if self._rules is None:
            self._rules = self._parse_rules(self._req("GET", "/api/v3/exchangeInfo"))
        return self._rules

    def book(self, symbol):
        d = self._req("GET", "/api/v3/ticker/bookTicker", {"symbol": symbol})
        return float(d["bidPrice"]), float(d["askPrice"])

    def place(self, o):
        if o.tif == "GTX":                           # 現貨的 post-only 是 LIMIT_MAKER
            p = dict(symbol=o.symbol, side=o.side, type="LIMIT_MAKER", quantity=f"{o.qty:.12g}",
                     price=f"{o.price:.12g}", newClientOrderId=o.client_id)
        else:
            p = dict(symbol=o.symbol, side=o.side, type=o.type, quantity=f"{o.qty:.12g}", newClientOrderId=o.client_id)
            if o.type == "LIMIT":
                p.update(price=f"{o.price:.12g}", timeInForce=o.tif)
        try:
            return self._to_order(self._req("POST", "/api/v3/order", p | {"newOrderRespType": "FULL"}, signed=True),
                                  o.symbol)
        except ExchangeError as e:
            if e.code == -2010 and o.tif == "GTX":   # LIMIT_MAKER 會立即成交 → 視同 post-only 被拒
                o.status = "EXPIRED"
                return o
            raise

    def get(self, symbol, client_id):
        try:
            return self._to_order(self._req("GET", "/api/v3/order", dict(symbol=symbol, origClientOrderId=client_id),
                                            signed=True), symbol)
        except ExchangeError as e:
            if e.code == -2013:
                return None
            raise

    def cancel(self, symbol, client_id):
        try:
            return self._to_order(self._req("DELETE", "/api/v3/order", dict(symbol=symbol, origClientOrderId=client_id),
                                            signed=True), symbol)
        except ExchangeError as e:
            if e.code in (-2011, -2013):
                return self.get(symbol, client_id)
            raise

    def positions(self):
        acc = self._req("GET", "/api/v3/account", signed=True)
        return {b["asset"] + "USDT": float(b["free"]) + float(b["locked"]) for b in acc["balances"]
                if b["asset"] != "USDT" and float(b["free"]) + float(b["locked"]) > 0}

    def equity(self):
        """USDT ＋ 持有幣種按中價計的市值（只算有 USDT 交易對的）。"""
        acc = self._req("GET", "/api/v3/account", signed=True)
        total, rules = 0.0, self.rules()
        for b in acc["balances"]:
            q = float(b["free"]) + float(b["locked"])
            if q <= 0:
                continue
            if b["asset"] == "USDT":
                total += q
            elif b["asset"] + "USDT" in rules:
                bid, ask = self.book(b["asset"] + "USDT")
                total += q * (bid + ask) / 2
        return total

    def prepare(self, symbols, leverage):
        pass


# =====================================================================
# 模擬交易所（測試與 dry-run 用）
# =====================================================================
@dataclass
class SimExchange(ExchangeAPI):
    """簡化的撮合：
      - 會立即成交的限價單（買價 ≥ ask）→ 以 ask 成交，最多吃到 depth 的量（IOC 剩餘取消；GTX 直接拒絕）
      - 被動掛單 → 每次被查詢時成交剩餘量的 passive_fill 比例
      - fail_next：下一次 place 先成交再丟出網路錯誤（測試冪等性）
    """
    quotes: dict[str, tuple[float, float]]
    sym_rules: dict[str, SymbolRules]
    venue: str = "perp"
    cash: float = 1_000_000.0
    depth: float = float("inf")
    passive_fill: float = 0.5
    pos: dict[str, float] = field(default_factory=dict)
    orders: dict[str, Order] = field(default_factory=dict)
    fail_next: int = 0
    n_place: int = 0
    log: list = field(default_factory=list)

    def rules(self):
        return self.sym_rules

    def book(self, symbol):
        return self.quotes[symbol]

    def _fill(self, o: Order, q: float, px: float):
        if q <= 0:
            return
        o.avg_price = (o.avg_price * o.filled + px * q) / (o.filled + q)
        o.filled += q
        sgn = 1 if o.side == "BUY" else -1
        self.pos[o.symbol] = self.pos.get(o.symbol, 0.0) + sgn * q
        self.cash -= sgn * q * px
        o.status = "FILLED" if o.filled >= o.qty - 1e-12 else "PARTIALLY_FILLED"
        self.log.append((o.client_id, o.side, q, px))

    def place(self, o):
        if o.client_id in self.orders:
            raise ExchangeError("duplicate clientOrderId", -4015)
        self.n_place += 1
        bid, ask = self.quotes[o.symbol]
        o = Order(**{**o.__dict__})
        if self.venue == "spot" and o.side == "SELL" and self.pos.get(o.symbol, 0) < o.qty - 1e-9:
            o.status = "REJECTED"
            return o
        crosses = (o.type == "MARKET") or (o.side == "BUY" and o.price >= ask) or (o.side == "SELL" and o.price <= bid)
        if crosses and o.tif == "GTX":
            o.status = "EXPIRED"
        elif crosses:
            self._fill(o, min(o.qty, self.depth), ask if o.side == "BUY" else bid)
            if o.status != "FILLED" and (o.tif == "IOC" or o.type == "MARKET"):
                o.status = "EXPIRED" if o.filled == 0 else "CANCELED"
        self.orders[o.client_id] = o
        if self.fail_next:
            self.fail_next -= 1
            raise ExchangeError("network: simulated timeout after send", retriable=True)
        return Order(**o.__dict__)

    def get(self, symbol, client_id):
        o = self.orders.get(client_id)
        if o is None:
            return None
        if o.status in ("NEW", "PARTIALLY_FILLED") and o.type == "LIMIT":
            step = self.sym_rules[o.symbol].step
            q = (o.qty - o.filled) * self.passive_fill
            q = math.floor(q / step + 1e-9) * step if step > 0 else q     # 真實交易所的成交量是 step 的整數倍
            self._fill(o, min(q, o.qty - o.filled), o.price)
        return Order(**o.__dict__)

    def cancel(self, symbol, client_id):
        o = self.orders.get(client_id)
        if o and o.status in ("NEW", "PARTIALLY_FILLED"):
            o.status = "CANCELED"
        return Order(**o.__dict__) if o else None

    def positions(self):
        return {k: v for k, v in self.pos.items() if abs(v) > 1e-12}

    def equity(self):
        return self.cash + sum(q * sum(self.quotes[s]) / 2 for s, q in self.pos.items())

    def prepare(self, symbols, leverage):
        pass
