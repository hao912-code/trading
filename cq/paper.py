"""紙上交易記錄：每天用登記凍結的設定跑一次（與鎖箱評估同一條流程），只追加、不覆寫地寫入 paper/。

  paper/daily.csv     鎖箱期起每日模擬損益（毛報酬、資金費率、成本、淨報酬、NAV、曝險、換手）
  paper/targets.csv   每個調倉訊號日的目標權重（長表：signal_date, symbol, weight）
  paper/orders.csv    每次新訊號相對上一期目標的模擬下單（以 NAV × capital 換算名目金額）
  paper/runs.csv      每次執行的紀錄（時間、數據最後日、雜湊、新增筆數、與過去紀錄的差異）
  paper/discrepancies.csv  重算後與已記錄數值不一致的日子（數據回補或程式修改時會出現）

紀律：這些檔案就是鎖箱期的數據。鎖箱打開（滿 lockbox_min_days 天）之前，不要依據其中的績效調整策略。
"""
from __future__ import annotations

import logging
import os
from datetime import datetime, timezone

import pandas as pd

from .data import load_data
from .lockbox import load_registered, code_hash, approved_code_hashes
from . import monitor
from .pipeline import run_strategy

log = logging.getLogger(__name__)
DAILY_COLS = ["gross_ret", "funding", "cost", "net_ret", "nav", "turnover", "long_exp", "short_exp",
              "n_pos", "n_delisted", "btc_w"]


def _append(path: str, df: pd.DataFrame, key: list[str]) -> tuple[int, pd.DataFrame]:
    """追加新列；已存在的 key 不覆寫，回傳（新增筆數, 與既有值不一致的列）。"""
    if df.empty:
        return 0, pd.DataFrame()
    if not os.path.exists(path):
        df.to_csv(path, index=False)
        return len(df), pd.DataFrame()
    old = pd.read_csv(path)
    for k in key:
        old[k] = old[k].astype(str)
        df[k] = df[k].astype(str)
    merged = df.merge(old, on=key, how="left", suffixes=("", "_old"), indicator=True)
    new = df[(merged["_merge"] == "left_only").values]
    num = [c for c in df.columns if c not in key and f"{c}_old" in merged and pd.api.types.is_numeric_dtype(df[c])]
    both = merged[merged["_merge"] == "both"]
    diff = pd.DataFrame()
    if num and not both.empty:
        bad = pd.concat([(both[c] - both[f"{c}_old"]).abs() > 1e-6 * (1 + both[f"{c}_old"].abs()) for c in num],
                        axis=1).any(axis=1)
        diff = both.loc[bad, key + [x for c in num for x in (c, f"{c}_old")]]
    if len(new):
        new.to_csv(path, mode="a", header=False, index=False)
    return len(new), diff


def run(lockbox_dir: str = "lockbox", out_dir: str = "paper"):
    os.makedirs(out_dir, exist_ok=True)
    reg, c = load_registered(lockbox_dir)
    code_now = code_hash()
    p, uni = load_data(c, allow_lockbox=True)
    res = run_strategy(c, p, uni, alpha=reg["frozen_alpha"], is_end=pd.Timestamp(reg["is_end"]),
                       factors=reg["frozen_factors"])
    bt, tg = res["bt"], res["targets"]
    start = pd.Timestamp(reg["lockbox_start"])
    last = p["close"].index[-1]

    # 1. 每日損益（鎖箱期起）
    pre = bt.loc[bt.index < start, "nav"]
    nav0 = float(pre.iloc[-1]) if len(pre) else 1.0            # 紙上 NAV 以鎖箱起點前一日 = 1.0
    daily = bt.loc[bt.index >= start, DAILY_COLS].reset_index()
    daily["nav"] = daily["nav"] / nav0
    daily["date"] = daily["date"].dt.strftime("%Y-%m-%d")
    n_daily, diff_daily = _append(os.path.join(out_dir, "daily.csv"), daily, ["date"])

    # 2. 目標權重：鎖箱期開始時仍在持有的那一期 + 之後每一期
    first_sig = tg.index[tg.index < start].max() if (tg.index < start).any() else tg.index[0]
    t = tg.loc[tg.index >= first_sig]
    tl = t.stack().rename("weight").reset_index()
    tl.columns = ["signal_date", "symbol", "weight"]
    tl = tl[tl["weight"].abs() > 1e-6]
    tl["signal_date"] = pd.to_datetime(tl["signal_date"]).dt.strftime("%Y-%m-%d")
    n_tg, diff_tg = _append(os.path.join(out_dir, "targets.csv"), tl, ["signal_date", "symbol"])

    # 3. 模擬下單：每個新訊號日相對上一期目標的變動
    tpath = os.path.join(out_dir, "targets.csv")
    allt = pd.read_csv(tpath).pivot_table(index="signal_date", columns="symbol", values="weight").fillna(0.0)
    opath = os.path.join(out_dir, "orders.csv")
    done = set(pd.read_csv(opath)["signal_date"].astype(str)) if os.path.exists(opath) else set()
    nav_by_day = bt["nav"]
    rows = []
    for i, d in enumerate(allt.index):
        if d in done:
            continue
        prev = allt.iloc[i - 1] if i > 0 else allt.iloc[i] * 0
        chg = (allt.iloc[i] - prev)
        chg = chg[chg.abs() > 1e-6]
        nav = float(nav_by_day.asof(pd.Timestamp(d))) / nav0 if pd.Timestamp(d) >= start else 1.0
        exec_day = (pd.Timestamp(d) + pd.Timedelta(days=c.exec_lag)).strftime("%Y-%m-%d")
        for sym, dw in chg.items():
            rows.append({"signal_date": d, "exec_date": exec_day, "symbol": sym,
                         "side": "BUY" if dw > 0 else "SELL", "weight_change": round(float(dw), 6),
                         "target_weight": round(float(allt.iloc[i][sym]), 6),
                         "notional_usdt": round(abs(float(dw)) * c.capital * nav, 2)})
    n_ord = 0
    if rows:
        od = pd.DataFrame(rows)
        od.to_csv(opath, mode="a", header=not os.path.exists(opath), index=False)
        n_ord = len(od)

    # 4. 差異與執行紀錄
    diffs = [d.assign(file=f) for d, f in [(diff_daily, "daily.csv"), (diff_tg, "targets.csv")] if not d.empty]
    dpath = os.path.join(out_dir, "discrepancies.csv")
    if diffs:
        dd = pd.concat(diffs)
        key = [c for c in ("file", "date", "signal_date", "symbol") if c in dd.columns]
        dd["key"] = dd[key].astype(str).agg("|".join, axis=1)
        if os.path.exists(dpath):                     # 同一筆差異只記錄、只示警一次
            seen = set(pd.read_csv(dpath)["key"].astype(str))
            dd = dd[~dd["key"].isin(seen)]
        diffs = [dd] if len(dd) else []
        if len(dd):
            dd = dd.assign(code_hash=code_now, detected_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
            cols = ["detected_at", "code_hash", "key"] + [c for c in dd.columns if c not in ("detected_at", "code_hash", "key")]
            if os.path.exists(dpath):                 # 欄位可能因檔案不同而不同 → 讀舊檔合併後重寫（只增不刪）
                old = pd.read_csv(dpath)
                pd.concat([old, dd[cols]], ignore_index=True).to_csv(dpath, index=False)
            else:
                dd[cols].to_csv(dpath, index=False)
            log.warning("重算結果與已記錄值有 %d 筆新的不一致，已寫入 discrepancies.csv（不覆寫原紀錄）", len(dd))
    run_row = pd.DataFrame([{
        "run_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data_last_date": str(last.date()), "lockbox_days": int((bt.index >= start).sum()),
        "latest_signal_date": str(tg.index[-1].date()),
        "next_signal_date": str((tg.index[-1] + pd.Timedelta(days=c.rebalance_every)).date()),
        "new_daily_rows": n_daily, "new_target_rows": n_tg, "new_order_rows": n_ord,
        "discrepancies": int(sum(len(d) for d in diffs)),
        "config_hash": reg["config_hash"], "code_hash": code_now,
        "code_changed_since_registration": code_now not in approved_code_hashes(lockbox_dir, reg),
    }])
    rpath = os.path.join(out_dir, "runs.csv")
    run_row.to_csv(rpath, mode="a", header=not os.path.exists(rpath), index=False)

    # 刻意不印績效：鎖箱打開前不該看
    r = run_row.iloc[0]
    print(f"紙上交易記錄完成｜數據至 {r['data_last_date']}｜鎖箱期已累積 {r['lockbox_days']} 天"
          f"｜最新訊號日 {r['latest_signal_date']}，下次 {r['next_signal_date']}")
    print(f"新增：每日損益 {n_daily} 筆、目標權重 {n_tg} 筆、模擬下單 {n_ord} 筆；不一致 {r['discrepancies']} 筆")
    if r["code_changed_since_registration"]:
        print("⚠ 程式碼雜湊不在登記或已記錄的修正中（lockbox/amendments.json）")

    # 5. 健康檢查（只看運作狀態，不看績效）
    monitor.check(out_dir, reg, c, p, uni, tg, res["X"], r, code_now, approved_code_hashes(lockbox_dir, reg))
