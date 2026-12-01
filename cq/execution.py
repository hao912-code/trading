"""執行層：目標權重 → 風控檢查 → 下單計畫 → 分批限價執行 → 成交紀錄。

流程
  1. pre-trade 風控：總曝險、單一權重、對沖大小、單次換手、單筆金額上限；KILL 檔案存在則拒絕交易
  2. 日內虧損上限：權益相對當日起始權益跌破 daily_loss_limit → 全部平倉並建立 KILL 檔案
  3. 下單計畫：依各幣「有永續 → 永續；沒有 → 現貨（只能做多）」分配；數量依 stepSize 取整；
     太小的調整略過；縮減部位的永續單加 reduceOnly
  4. 分批執行（TWAP）：每批先掛 post-only 被動單於買一/賣一，等待後未成交就撤單、依最新報價追價；
     最後一批改用有價格上限的 IOC（最多比買賣價差多付 max_slip_bps）；仍未成交的量記為缺口，不會用市價硬吃
  5. 冪等：每張子單有唯一 clientOrderId；送單時網路錯誤 → 先用 clientOrderId 查詢，確認沒送出才重送
"""
from __future__ import annotations

import itertools
import json
import logging
import math
import os
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone

import pandas as pd

from .exchange import ExchangeAPI, ExchangeError, Order, SymbolRules

log = logging.getLogger(__name__)
_RUN_SEQ = itertools.count()


# =====================================================================
# 風控
# =====================================================================
@dataclass
class RiskLimits:
    max_long_gross: float = 1.05        # 多頭總曝險上限（不含對沖）
    max_short_gross: float = 0.55       # 空頭總曝險上限（不含對沖）
    max_weight: float = 0.155           # 單一幣種權重上限（不含對沖）
    max_hedge: float = 1.5              # |對沖部位| 上限
    max_turnover: float = 1.5           # 單次調倉 Σ|Δw| 上限
    max_order_frac: float = 0.20        # 單一幣種一次調整的名目 / 權益 上限
    daily_loss_limit: float = -0.05     # 權益較當日起始跌超過 5% → 全部平倉並停機
    drawdown_demote: float = -0.2366    # 自高點回撤超過 IS 最大回撤 → 警示：依決策規則降一級（人工調資金）
    drawdown_stop: float = -0.355       # 自高點回撤超過 IS 最大回撤 1.5 倍 → 全部平倉並停機
    min_trade_frac: float = 0.002       # 小於權益 0.2% 的調整略過
    kill_file: str = "live/KILL"


def limits_from_rules(lockbox_dir: str = "lockbox", **kw) -> RiskLimits:
    """停損門檻以 lockbox/decision_rules.json 為準（單一來源），其他欄位用預設或 kw 覆寫。"""
    path = os.path.join(lockbox_dir, "decision_rules.json")
    if not os.path.exists(path):
        return RiskLimits(**kw)
    s = json.load(open(path))["stops"]
    return RiskLimits(**{"daily_loss_limit": s["daily_loss_limit"], "drawdown_demote": s["demote_drawdown"],
                         "drawdown_stop": s["stop_drawdown"], **kw})


class RiskError(Exception):
    pass


def check_targets(w: pd.Series, hedge_symbol: str | None, lim: RiskLimits, current_w: pd.Series | None = None):
    """違反任何一項就丟出 RiskError（不會靜默截斷：權重有問題代表上游有 bug，應該停下來）。"""
    errs = []
    if not w.map(math.isfinite).all():
        errs.append("目標權重含 NaN/inf")
    core = w.drop(hedge_symbol) if hedge_symbol in w.index else w
    lg, sg = core[core > 0].sum(), -core[core < 0].sum()
    if lg > lim.max_long_gross:
        errs.append(f"多頭總曝險 {lg:.3f} > {lim.max_long_gross}")
    if sg > lim.max_short_gross:
        errs.append(f"空頭總曝險 {sg:.3f} > {lim.max_short_gross}")
    if len(core) and core.abs().max() > lim.max_weight:
        errs.append(f"單一權重 {core.abs().idxmax()} {core.abs().max():.3f} > {lim.max_weight}")
    if hedge_symbol and abs(w.get(hedge_symbol, 0.0)) > lim.max_hedge:
        errs.append(f"對沖部位 {w.get(hedge_symbol, 0.0):.3f} 超過 ±{lim.max_hedge}")
    if current_w is not None and current_w.abs().sum() > 0.1:      # 從空倉建倉時不檢查換手
        to = (w.reindex(w.index.union(current_w.index), fill_value=0)
              - current_w.reindex(w.index.union(current_w.index), fill_value=0)).abs().sum()
        if to > lim.max_turnover:
            errs.append(f"單次換手 {to:.2f} > {lim.max_turnover}")
    if errs:
        raise RiskError("；".join(errs))


def check_kill(lim: RiskLimits):
    if os.path.exists(lim.kill_file):
        raise RiskError(f"停機中：{lim.kill_file} 存在（內容：{open(lim.kill_file).read().strip()}）。確認原因後手動刪除才能恢復")


def check_daily_loss(equity: float, lim: RiskLimits, state_path: str = "live/state.json") -> tuple[bool, float]:
    """回傳（是否觸發, 當日報酬）。每天第一次呼叫時記錄起始權益。"""
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    st = json.load(open(state_path)) if os.path.exists(state_path) else {}
    if st.get("date") != today:
        st = {"date": today, "start_equity": equity}
        os.makedirs(os.path.dirname(state_path) or ".", exist_ok=True)
        json.dump(st, open(state_path, "w"))
    ret = equity / st["start_equity"] - 1
    return ret < lim.daily_loss_limit, ret


def check_drawdown(equity: float, lim: RiskLimits, state_path: str = "live/state.json") -> tuple[str, float]:
    """自高點回撤；回傳（'ok' / 'demote' / 'stop', 回撤）。入金或出金後請刪除 state 檔裡的 peak_equity 重新起算。"""
    st = json.load(open(state_path)) if os.path.exists(state_path) else {}
    peak = max(st.get("peak_equity", equity), equity)
    st["peak_equity"] = peak
    os.makedirs(os.path.dirname(state_path) or ".", exist_ok=True)
    json.dump(st, open(state_path, "w"))
    dd = equity / peak - 1
    return ("stop" if dd <= lim.drawdown_stop else "demote" if dd <= lim.drawdown_demote else "ok"), dd


def trip_kill(lim: RiskLimits, reason: str):
    os.makedirs(os.path.dirname(lim.kill_file) or ".", exist_ok=True)
    with open(lim.kill_file, "w") as fh:
        fh.write(f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} {reason}\n")
    log.error("KILL：%s", reason)


# =====================================================================
# 取整
# =====================================================================
def round_step(x: float, step: float) -> float:
    """往零方向取整到 step 的倍數（避免超量）。"""
    if step <= 0:
        return x
    n = math.floor(abs(x) / step + 1e-9)
    return math.copysign(round(n * step, 12), x)


def round_price(px: float, tick: float, side: str) -> float:
    """買單往下、賣單往上取整：被動單不會意外穿價，IOC 的價格上限也不會被突破。"""
    if tick <= 0:
        return px
    n = math.floor(px / tick + 1e-9) if side == "BUY" else math.ceil(px / tick - 1e-9)
    return round(n * tick, 12)


# =====================================================================
# 下單計畫
# =====================================================================
@dataclass
class Intent:
    symbol: str
    venue: str
    side: str
    qty: float
    reduce_only: bool
    arrival_mid: float
    target_w: float
    current_qty: float
    filled: float = 0.0
    cost_quote: float = 0.0
    orders_sent: int = 0
    status: str = "PENDING"
    note: str = ""

    @property
    def remaining(self) -> float:
        return max(self.qty - self.filled, 0.0)


def plan(target_w: pd.Series, apis: dict[str, ExchangeAPI], venue_of: dict[str, str], equity: float,
         lim: RiskLimits, hedge_symbol: str | None = None) -> list[Intent]:
    pos = {v: api.positions() for v, api in apis.items()}
    syms = set(target_w.index[target_w.abs() > 1e-9])
    for v, ps in pos.items():
        syms |= {s for s in ps if venue_of.get(s, v) == v}
    intents = []
    for s in sorted(syms):
        v = venue_of.get(s)
        if v is None or v not in apis:
            raise RiskError(f"{s} 沒有可交易的市場")
        tw = float(target_w.get(s, 0.0))
        if v == "spot" and tw < -1e-9:
            raise RiskError(f"{s} 只能在現貨交易，不能放空（目標 {tw:.4f}）")
        api = apis[v]
        r: SymbolRules = api.rules()[s]
        bid, ask = api.book(s)
        mid = (bid + ask) / 2
        cur = pos[v].get(s, 0.0)
        tgt_qty = tw * equity / mid
        delta = round_step(tgt_qty - cur, r.step)
        if tw == 0 and abs(cur) > 0:                 # 平倉：全部平掉（取整後可能剩殘量）
            delta = -cur if r.step <= 0 else -round_step(cur, r.step)
        notional = abs(delta) * mid
        if notional < max(r.min_notional, lim.min_trade_frac * equity) or abs(delta) < r.min_qty:
            continue
        cap = lim.max_hedge if s == hedge_symbol else lim.max_order_frac      # 對沖部位用自己的上限
        if notional > cap * equity:
            raise RiskError(f"{s} 單筆調整 {notional:,.0f} 超過權益的 {cap:.0%}")
        reduce = v == "perp" and cur != 0 and (cur > 0) == (delta < 0) and abs(delta) <= abs(cur) + 1e-12
        intents.append(Intent(symbol=s, venue=v, side="BUY" if delta > 0 else "SELL", qty=abs(delta),
                              reduce_only=reduce, arrival_mid=mid, target_w=tw, current_qty=cur))
    # 先賣後買：先釋放保證金 / 現貨資金
    return sorted(intents, key=lambda x: (x.side == "BUY", -x.qty * x.arrival_mid))


# =====================================================================
# 執行
# =====================================================================
@dataclass
class ExecParams:
    slices: int = 3                 # 分幾批
    slice_interval: float = 60.0    # 批與批之間（秒）
    passive_wait: float = 10.0      # 被動單等待成交（秒）
    chase: int = 2                  # 每批追價次數
    max_slip_bps: float = 30.0      # 最後一批 IOC 的價格上限：買一/賣一再加上這個 bps
    place_retries: int = 3


class Executor:
    def __init__(self, apis: dict[str, ExchangeAPI], params: ExecParams = ExecParams(), sleep=time.sleep,
                 run_id: str | None = None):
        self.apis, self.p, self.sleep = apis, params, sleep
        # 時間 + 程序內流水號 + 6 bytes 隨機碼：同一秒內先調倉再緊急平倉，clientOrderId 也不會重複
        # （重複會被交易所拒單）。同一程序內由流水號保證唯一；跨程序由隨機碼（2^48）避免碰撞
        self.run_id = run_id or (datetime.now(timezone.utc).strftime("%y%m%d%H%M%S")
                                 + f"{next(_RUN_SEQ) % 1000:03d}" + os.urandom(6).hex())
        self.seq = 0

    def _cid(self) -> str:
        self.seq += 1
        return f"cq{self.run_id}x{self.seq:04d}"          # 2+27+1+4 = 34 ≤ 36 字元、每張子單唯一

    def _place(self, api: ExchangeAPI, o: Order, it: Intent) -> Order | None:
        """冪等送單：網路錯誤後先查詢同一 clientOrderId，避免重複下單。"""
        for k in range(self.p.place_retries):
            try:
                it.orders_sent += 1
                return api.place(o)
            except ExchangeError as e:
                if not e.retriable:
                    it.note = f"拒單：{e}"
                    log.warning("%s 拒單：%s", o.symbol, e)
                    return None
                found = api.get(o.symbol, o.client_id)
                if found is not None:
                    return found
                self.sleep(1 + k)
        it.note = "送單重試失敗"
        return None

    def _settle(self, api: ExchangeAPI, it: Intent, o: Order | None):
        if o is None:
            return
        if o.status in ("NEW", "PARTIALLY_FILLED"):
            o = api.cancel(o.symbol, o.client_id) or o
        it.filled += o.filled
        it.cost_quote += o.filled * o.avg_price

    def _child(self, api, it, qty, price, tif):
        r = api.rules()[it.symbol]
        q = round_step(qty, r.step)
        if q < r.min_qty or q * price < r.min_notional:
            return None
        return Order(symbol=it.symbol, side=it.side, qty=q, client_id=self._cid(), price=price,
                     type="LIMIT", tif=tif, reduce_only=it.reduce_only)

    def execute(self, intents: list[Intent]) -> list[Intent]:
        n = self.p.slices
        for k in range(n):
            last = k == n - 1
            for it in intents:
                if it.remaining <= 0:
                    continue
                api = self.apis[it.venue]
                r = api.rules()[it.symbol]
                want = it.remaining if last else it.remaining / (n - k)
                if not last:
                    # 被動：掛在買一/賣一，等待；未成交則撤單、依最新報價追價
                    for _ in range(self.p.chase + 1):
                        need = min(want, it.remaining)
                        bid, ask = api.book(it.symbol)
                        px = round_price(bid if it.side == "BUY" else ask, r.tick, it.side)
                        o = self._child(api, it, need, px, "GTX")
                        if o is None:
                            break
                        before = it.filled
                        o = self._place(api, o, it)
                        if o is not None and o.status in ("NEW", "PARTIALLY_FILLED"):
                            self.sleep(self.p.passive_wait)
                            o = api.get(o.symbol, o.client_id) or o
                        self._settle(api, it, o)
                        want -= it.filled - before
                        if want <= r.step:
                            break
                else:
                    # 最後一批：有價格上限的 IOC，絕不用市價單
                    bid, ask = api.book(it.symbol)
                    cap = ask * (1 + self.p.max_slip_bps / 1e4) if it.side == "BUY" else bid * (1 - self.p.max_slip_bps / 1e4)
                    o = self._child(api, it, it.remaining, round_price(cap, r.tick, it.side), "IOC")
                    if o is not None:
                        self._settle(api, it, self._place(api, o, it))
            if not last and any(it.remaining > 0 for it in intents):
                self.sleep(self.p.slice_interval)
        for it in intents:
            step = self.apis[it.venue].rules()[it.symbol].step
            it.status = "FILLED" if it.remaining <= step + 1e-12 else ("PARTIAL" if it.filled > 0 else "UNFILLED")
        return intents


def report(intents: list[Intent], run_id: str, path: str | None = "live/executions.csv") -> pd.DataFrame:
    rows = []
    for it in intents:
        avg = it.cost_quote / it.filled if it.filled else float("nan")
        sgn = 1 if it.side == "BUY" else -1
        rows.append({"run_id": run_id, "ts_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                     "symbol": it.symbol, "venue": it.venue, "side": it.side, "reduce_only": it.reduce_only,
                     "target_w": round(it.target_w, 6), "requested": it.qty, "filled": it.filled,
                     "fill_ratio": it.filled / it.qty if it.qty else 1.0, "arrival_mid": it.arrival_mid,
                     "avg_price": avg, "slippage_bps": sgn * (avg / it.arrival_mid - 1) * 1e4 if it.filled else float("nan"),
                     "notional": it.cost_quote, "orders_sent": it.orders_sent, "status": it.status, "note": it.note})
    df = pd.DataFrame(rows)
    if path and len(df):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        df.to_csv(path, mode="a", header=not os.path.exists(path), index=False)
    return df


def flatten(apis: dict[str, ExchangeAPI], params: ExecParams = ExecParams(slices=1), sleep=time.sleep) -> pd.DataFrame:
    """緊急全部平倉：所有市場的所有部位，以有價格上限的 IOC 一次送出。"""
    intents = []
    for v, api in apis.items():
        for s, q in api.positions().items():
            if s not in api.rules():
                continue
            if abs(q) < api.rules()[s].min_qty:          # 低於最小單位的零頭（例如現貨手續費扣幣）賣不掉，視為已平倉
                log.info("%s 零頭 %g 低於最小單位，略過", s, q)
                continue
            bid, ask = api.book(s)
            intents.append(Intent(symbol=s, venue=v, side="SELL" if q > 0 else "BUY", qty=abs(q),
                                  reduce_only=(v == "perp"), arrival_mid=(bid + ask) / 2, target_w=0.0, current_qty=q))
    ex = Executor(apis, params, sleep=sleep)
    return report(ex.execute(intents), ex.run_id)


def rebalance(target_w: pd.Series, apis: dict[str, ExchangeAPI], hedge_symbol: str | None,
              lim: RiskLimits = RiskLimits(), params: ExecParams = ExecParams(), sleep=time.sleep,
              state_path: str = "live/state.json", log_path: str | None = "live/executions.csv") -> pd.DataFrame:
    """完整流程：停機檢查 → 日內虧損檢查 → 權重風控 → 計畫 → 執行 → 紀錄。"""
    check_kill(lim)
    equity = sum(api.equity() for api in apis.values())
    hit, ret = check_daily_loss(equity, lim, state_path)
    if hit:
        trip_kill(lim, f"當日權益變動 {ret:.2%} 低於 {lim.daily_loss_limit:.0%}")
        return flatten(apis, sleep=sleep)
    level, dd = check_drawdown(equity, lim, state_path)
    if level == "stop":
        trip_kill(lim, f"自高點回撤 {dd:.1%} 超過 {lim.drawdown_stop:.1%}（決策規則：停機並檢討）")
        return flatten(apis, sleep=sleep)
    if level == "demote":
        log.warning("自高點回撤 %.1f%% 超過 IS 最大回撤 %.1f%%：依決策規則應降一級（請人工調降投入資金）",
                    dd * 100, lim.drawdown_demote * 100)
    venue_of = {}
    for v in ("spot", "perp"):                       # perp 優先：同一幣兩邊都有時用永續
        if v in apis:
            venue_of.update({s: v for s in apis[v].rules()})
    cur_w = pd.Series({s: q * sum(apis[v].book(s)) / 2 / equity
                       for v, api in apis.items() for s, q in api.positions().items() if s in api.rules()}, dtype=float)
    check_targets(target_w, hedge_symbol, lim, cur_w)
    intents = plan(target_w, apis, venue_of, equity, lim, hedge_symbol)
    ex = Executor(apis, params, sleep=sleep)
    return report(ex.execute(intents), ex.run_id, log_path)
