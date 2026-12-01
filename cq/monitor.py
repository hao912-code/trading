"""每日健康檢查：只看「系統有沒有正常運作」，刻意不看任何報酬或績效（避免污染鎖箱期）。

結果追加到 paper/health.csv，最新狀態寫入 paper/health_latest.json。
`python main.py health` 讀取最新狀態，有 FAIL 就以非零代碼結束 → GitHub Actions 標記失敗並寄信通知。
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from .config import Config


def _check(name: str, ok: bool, value, expect: str) -> dict:
    return {"check": name, "status": "PASS" if ok else "FAIL", "value": value, "expect": expect}


def check(out_dir: str, reg: dict, c: Config, p: dict, uni: pd.DataFrame, tg: pd.DataFrame,
          X: pd.DataFrame, run_row: pd.Series, code_now: str, approved: dict) -> list[dict]:
    today = pd.Timestamp(datetime.now(timezone.utc).date())
    last = p["close"].index[-1]
    is_end = pd.Timestamp(reg["is_end"])
    res = []

    # --- 數據 ---
    lag = (today - last).days
    res.append(_check("數據新鮮度（最後一日距今天數）", lag <= 2, lag, "≤ 2 天"))
    traded = p["traded"].sum(axis=1)
    med = float(traded.iloc[-31:-1].median())
    res.append(_check("最後一日有成交的幣種數 / 前 30 日中位數", traded.iloc[-1] >= 0.9 * med,
                      f"{int(traded.iloc[-1])} / {med:.0f}", "≥ 90%"))
    n_uni = int(uni.iloc[-1].sum())
    is_mean = float(uni.loc[uni.index <= is_end].sum(axis=1).loc[lambda s: s > 0].mean())
    res.append(_check("幣池大小 / IS 平均", 0.6 * is_mean <= n_uni <= 1.4 * is_mean,
                      f"{n_uni} / {is_mean:.1f}", "介於 60%–140%"))
    sh = float((p["shortable"].iloc[-1] & uni.iloc[-1]).sum() / max(n_uni, 1))
    res.append(_check("幣池中可放空（有永續）比例", sh >= 0.5, f"{sh:.0%}", "≥ 50%"))
    xd = X.index.get_level_values("date")
    n_x = int((xd == xd.max()).sum())
    res.append(_check("最新一日有完整因子的幣數", n_x >= 0.8 * n_uni and xd.max() == last,
                      f"{n_x}（{xd.max().date()}）", f"≥ 80% 幣池且日期 = {last.date()}"))

    # --- 目標權重（最新一期） ---
    d = tg.index[-1]
    w = tg.loc[d]
    hs = c.hedge_symbol if c.beta_hedge != "none" else None
    core = w.drop(hs) if hs in w.index else w
    lg, sg = float(core[core > 0].sum()), float(-core[core < 0].sum())
    res.append(_check("目標權重無缺值", bool(np.isfinite(w.values).all()), int((~np.isfinite(w.values)).sum()), "0"))
    res.append(_check("多頭總曝險", 0.5 <= lg <= c.long_gross + 0.05, round(lg, 3), f"0.5–{c.long_gross + 0.05:.2f}"))
    res.append(_check("空頭總曝險（不含對沖）", sg <= c.short_gross + 0.05, round(sg, 3), f"≤ {c.short_gross + 0.05:.2f}"))
    mx = float(core.abs().max())
    res.append(_check("單一幣種最大權重（不含對沖）", mx <= c.max_weight + 1e-6, round(mx, 4), f"≤ {c.max_weight}"))
    if hs:
        hw = float(w.get(hs, 0.0))
        res.append(_check("BTC 對沖權重", -1.5 <= hw <= 0.5, round(hw, 3), "−1.5 ～ 0.5"))
    held = core[core.abs() > 1e-6].index
    outside = [s for s in held if not bool(uni.loc[d].get(s, False))]
    res.append(_check("持倉都在當期幣池內", not outside, ",".join(outside) or "-", "無"))
    shorts = core[core < -1e-6].index
    bad_short = [s for s in shorts if not bool(p["shortable"].loc[d].get(s, False))]
    res.append(_check("空頭都有永續合約", not bad_short, ",".join(bad_short) or "-", "無"))
    res.append(_check("持倉數", len(held) >= 5, len(held), "≥ 5"))
    age = (last - d).days
    res.append(_check("最新訊號日距數據最後一日", age < c.rebalance_every + 2, age, f"< {c.rebalance_every + 2} 天"))

    # --- 紀錄與程式碼 ---
    res.append(_check("本次重算與既有紀錄不一致筆數", int(run_row["discrepancies"]) == 0,
                      int(run_row["discrepancies"]), "0"))
    res.append(_check("程式碼雜湊為登記或已記錄的修正版本", code_now in approved, code_now, "在 approved 清單內"))

    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    df = pd.DataFrame(res).assign(run_at_utc=now, data_last_date=str(last.date()))
    path = os.path.join(out_dir, "health.csv")
    df[["run_at_utc", "data_last_date", "check", "status", "value", "expect"]].to_csv(
        path, mode="a", header=not os.path.exists(path), index=False)
    fails = [x for x in res if x["status"] == "FAIL"]
    with open(os.path.join(out_dir, "health_latest.json"), "w") as fh:
        json.dump({"run_at_utc": now, "data_last_date": str(last.date()),
                   "status": "FAIL" if fails else "PASS", "checks": res}, fh, ensure_ascii=False, indent=2, default=str)
    print(f"健康檢查：{'❌ ' + str(len(fails)) + ' 項失敗' if fails else '✅ 全部通過'}（{len(res)} 項）")
    for x in fails:
        print(f"  ✗ {x['check']}：{x['value']}（應為 {x['expect']}）")
    return res


def report(out_dir: str = "paper") -> int:
    path = os.path.join(out_dir, "health_latest.json")
    if not os.path.exists(path):
        print("找不到 health_latest.json：紙上交易今天可能沒有執行成功")
        return 1
    h = json.load(open(path))
    today = datetime.now(timezone.utc).date()
    ran = datetime.fromisoformat(h["run_at_utc"]).date()
    print(f"最新健康檢查 {h['run_at_utc']}（數據至 {h['data_last_date']}）：{h['status']}")
    for x in h["checks"]:
        print(f"  {'✓' if x['status'] == 'PASS' else '✗'} {x['check']}：{x['value']}（{x['expect']}）")
    if ran != today:
        print(f"✗ 健康檢查不是今天產生的（{ran}）")
        return 1
    return 0 if h["status"] == "PASS" else 1


def watchdog(target: str, max_age_hours: float = 30.0) -> int:
    """檢查另一個排程最近是否成功執行（排程整天沒觸發時，它自己的健康檢查不會跑，所以要靠對方監督）。"""
    now = datetime.now(timezone.utc)
    if target == "paper":
        path, col = "paper/runs.csv", "run_at_utc"
    elif target == "costdata":
        path, col = "costdata/log.csv", "run_at_utc"
    else:
        raise ValueError(target)
    if not os.path.exists(path):
        print(f"✗ 找不到 {path}")
        return 1
    df = pd.read_csv(path)
    if target == "costdata":
        df = df[df["rows"] > 0]                      # 只算有抓到數據的
    if df.empty:
        print(f"✗ {path} 沒有成功紀錄")
        return 1
    last = pd.to_datetime(df[col]).max()
    age = (now - last.to_pydatetime()).total_seconds() / 3600
    ok = age <= max_age_hours
    print(f"{'✓' if ok else '✗'} {target} 最近一次成功：{last.isoformat()}（{age:.1f} 小時前，上限 {max_age_hours:.0f} 小時）")
    return 0 if ok else 1
