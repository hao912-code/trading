"""自主研究流程：事先宣告的網格 → 只用 IS 選參數 → 七大過度擬合驗證 → 正式驗收 → 報告 JSON。

紀律
  - 所有網格（strategies.PARAM_GRIDS）在看結果前就寫定；每一組都計入試驗次數 N（多重檢定用）
  - 每個「商品 × 策略家族」只用 IS Sharpe 選一組（IS 交易數 ≥ 30）；IS Sharpe ≥ 0.3 才進驗證
  - OOS（split 之後）只在驗證時看一次；驗證後不回頭調參數
"""
from __future__ import annotations

import json
import logging
import os
import sqlite3
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import engine, factors, validate
from .data import session_bars, daily_bars, yahoo_bars
from .specs import SPECS
from .strategies import STRATEGIES, PARAM_GRIDS, INTRADAY, INTRADAY_GRIDS, INTRADAY_GRIDS_60M, NEEDS, TX_ONLY
from . import intraday as intra
import hashlib

log = logging.getLogger(__name__)
SPLIT = "2022-01-01"
NIGHT_START = "2017-05-15"          # 夜盤開始日
OUT = os.path.join("results", "futures")
UNIVERSES = {
    # 名稱: (價格資料, 下單商品規格, 資金, 適用的策略種類)
    "TX→TMF": ("TX", "TMF", 2_000_000, ("daily", "session")),
    "NQ→MNQ": ("NQ", "MNQ", 100_000, ("daily",)),
    "TX1m→TMF": ("TX1m", "TMF", 2_000_000, ("intraday",)),
    "NQ60m→MNQ": ("NQ60m", "MNQ", 100_000, ("intraday",)),
    # 2026-12-07：同一套價格／日曆策略套到加密貨幣永續（事先登記於 research_log.md）
    "BTC→BTCUSDT": ("BTC", "BTCP", 100_000, ("daily",)),
    "ETH→ETHUSDT": ("ETH", "ETHP", 100_000, ("daily",)),
    # 2026-12-07 H10：ETH 均線交叉改用波動率目標部位（事先寫定 20% 年化、20 日波動、槓桿上限 3 倍；不調參）
    "ETHvol→ETHUSDT": ("ETH", "ETHP", 100_000, ("daily",)),
    # 2026-12-14 H13：台指動量改用波動率目標部位（與 H10 相同：20% 年化、20 日波動、上限 3 倍；不調參）
    "TXvol→TMF": ("TX", "TMF", 2_000_000, ("daily",)),
}
SIZING = {"ETHvol→ETHUSDT": dict(mode="vol", target_vol=0.20, vol_window=20),
          "TXvol→TMF": dict(mode="vol", target_vol=0.20, vol_window=20)}
ONLY = {"ETHvol→ETHUSDT": {"ma_cross"}, "TXvol→TMF": {"tsmom"}}
CRYPTO = ("BTC", "ETH")
NOT_FOR_CRYPTO = {"pre_holiday"}    # 24/7 市場沒有休市假期，長假前效應不適用
MIN_YEARS_FOR_ACCEPTANCE = 3.0      # 數據不足 3 年 → 只做探索，不做七大驗證與正式驗收
LEDGER = os.path.join("futures", "trials_ledger.json")
DESCRIPTIONS = {
    "ma_cross": "均線交叉：快線在慢線之上做多（ls 版之下做空）",
    "donchian": "通道突破：突破 N 日高點做多、跌破 M 日低點出場（ls 版對稱做空）",
    "tsmom": "時間序列動量：過去 N 日漲就做多（ls 版跌就做空）",
    "rsi_revert": "多頭趨勢中的短線超賣：收盤在長均線之上且 RSI 低於門檻時買進，RSI > 50 出場",
    "bollinger_revert": "布林通道回歸：跌破 −k 個標準差買進、回到均線出場（ls 版對稱）",
    "session_only": "時段效應：只在夜盤（或日盤）持有多單，可加趨勢濾網",
    "gap_fade": "夜盤過度反應回補：夜盤漲跌超過 k 倍標準差時，日盤反向操作",
    "nq_lead": "美股領先：日盤方向跟隨美國前一交易日 NQ 漲跌",
    "orb": "開盤區間突破：時段前 n 根的高低點被突破就順勢進場，收盤前平倉",
    "open_drive": "開盤動能延續：時段前 n 根的漲跌方向決定剩餘時間的方向，收盤前平倉",
    "chip_composite": "籌碼等權合成：大額法人淨部位、P/C 比、費半、TSM、台幣，事先定方向等權平均，只在日盤持倉",
    "chip_is_select": "籌碼樣本內篩選合成：樣本內 |t|≥2 的大額交易人部位與費半（反向），等權平均、訊號夠強才進場，只在日盤持倉",
    "chip_weekly": "大額交易人部位水準・週頻：前十大全體、前十大特定法人、前五大近月淨部位等權，每 5 或 10 個交易日調整，全天持有",
    "turn_of_month": "月初效應：只在月底最後幾個交易日到次月前幾個交易日持有多單（只看交易日曆）",
    "pre_holiday": "長假前效應：只在休市假期前最後幾個交易日（可含假期後第一天）持有多單（只看交易日曆）",
    "trend_holiday": "趨勢＋長假前疊加：均線 5/60 或 20 日動量（只做多）之外，長假前最後幾個交易日也持有多單（排除颱風等臨時停市）",
    "twd_flow": "台幣趨勢（外資資金流）：過去 L 日台幣升值做多、貶值做空（只做多版空手），日 K 全天持有",
    "nq_trend": "NQ 趨勢領先台指：NQ 過去 L 日上漲做多台指、下跌做空（只做多版空手），日 K 全天持有",
    "vix_term": "VIX 期限結構：VIX/VIX3M 低於門檻（正價差）做多、接近倒掛時做空（只做多版空手），日 K 全天持有",
    "night_vix": "夜盤×VIX 水準：VIX 高於自己過去一段期間的分位數時，只在當晚夜盤持有多單",
    "chip_ridge": "籌碼 Ridge 合成：同一組籌碼與美股因子＋夜盤報酬、動量，walk-forward 擬合權重，只在日盤持倉",
}


def load_universe(name: str) -> dict:
    src = UNIVERSES[name][0]
    if src == "TX1m":
        b = intra.load_combined_1m("TX").reset_index(drop=True)          # 券商長歷史＋期交所近期
        return {"intraday": b, "nq": None}
    if src == "NQ60m":
        b = intra.load_nq_intraday("60m").reset_index(drop=True)
        b["session"] = "all"
        return {"intraday": b, "nq": None}
    if src in CRYPTO:
        from .crypto import crypto_bars
        return {"daily": crypto_bars(src), "nq": None}
    if src == "TX":
        sb = session_bars("TX", "2008-01-01")
        db = daily_bars("TX").copy()
        db["date"] = db.index
        db["raw_open"] = sb.groupby("date")["raw_open"].first().reindex(db.index).values
        nq = yahoo_bars("NQ=F", "1d")
        from .chips import chip_factors
        chipf = chip_factors(pd.DatetimeIndex(sb["date"].unique()))
        from .chips import us_and_fx
        fx = us_and_fx()["usdtwd"]                                      # H14：已剔除壞點的 USD/TWD
        vix = pd.DataFrame({"vix": yahoo_bars("^VIX", "1d")["close"], "vix3m": yahoo_bars("^VIX3M", "1d")["close"]})   # H16、H17
        return {"daily": db, "session": sb, "nq": nq, "chips": chipf, "fx": fx, "vix": vix}
    nq = yahoo_bars("NQ=F", "1d").copy()
    nq = nq[nq.index >= "2001-01-01"]
    nq["date"] = nq.index
    nq["roll"] = False
    return {"daily": nq, "nq": nq}


def _bars_for(family: str, kind: str, data: dict) -> pd.DataFrame:
    if kind == "intraday":
        return data["intraday"]
    if kind == "daily":
        return data["daily"]
    sb = data["session"]
    if family in ("session_only", "gap_fade", "night_vix"):
        sb = sb[sb["date"] >= NIGHT_START]
    return sb.reset_index(drop=True)


def _signal(family: str, bars: pd.DataFrame, params: dict, data: dict) -> pd.Series:
    if family in INTRADAY:
        return INTRADAY[family](bars, **params)
    fn = STRATEGIES[family][1]
    need = NEEDS.get(family)
    return fn(bars, data[need], **params) if need else fn(bars, **params)


def _families(uni: str):
    price_src, _, _, kinds = UNIVERSES[uni]
    out = []
    for fam, (kind, _) in STRATEGIES.items():
        if kind in kinds and not (NEEDS.get(fam) and price_src != "TX") and not (price_src in CRYPTO and fam in NOT_FOR_CRYPTO):
            if (uni in ONLY and fam not in ONLY[uni]) or (fam in TX_ONLY and price_src != "TX"):
                continue
            out.append((fam, kind, PARAM_GRIDS[fam]))
    if "intraday" in kinds:
        grids = INTRADAY_GRIDS_60M if price_src == "NQ60m" else INTRADAY_GRIDS
        out += [(fam, "intraday", grids[fam]) for fam in INTRADAY]
    return out


def split_for(uni: str, data: dict) -> tuple[str, float]:
    """回傳（樣本內/外切點, 數據年數）。數據夠長用固定切點；探索模式用前 70% 時間。"""
    b = data["intraday"] if "intraday" in data else data["daily"]
    d = pd.to_datetime(b["date"])
    yrs = (d.max() - d.min()).days / 365.25
    if yrs >= MIN_YEARS_FOR_ACCEPTANCE and d.min() < pd.Timestamp(SPLIT) < d.max():
        return SPLIT, yrs
    days = np.sort(d.unique())
    return str(pd.Timestamp(days[int(len(days) * 0.7)]).date()), yrs


def update_ledger(allg: pd.DataFrame, extra: list[tuple[str, str, list]] | None = None) -> int:
    """累計試驗紀錄：每個（商品, 家族, 網格內容）只記一次；N = 歷來所有網格大小的總和（只增不減）。"""
    led = json.load(open(LEDGER)) if os.path.exists(LEDGER) else {}
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    for (uni, fam), g in allg.groupby(["universe", "family"], sort=False):
        sig = hashlib.sha256(json.dumps(sorted(g["key"]), ensure_ascii=False).encode()).hexdigest()[:12]
        k = f"{uni}|{fam}|{sig}"
        if k not in led:
            led[k] = {"universe": uni, "family": fam, "grid_size": len(g), "first_run": today}
    for uni, fam, keys in extra or []:                     # 非網格的試驗（例如組合）
        sig = hashlib.sha256(json.dumps(sorted(keys), ensure_ascii=False).encode()).hexdigest()[:12]
        k = f"{uni}|{fam}|{sig}"
        if k not in led:
            led[k] = {"universe": uni, "family": fam, "grid_size": len(keys), "first_run": today}
    with open(LEDGER, "w") as fh:
        json.dump(led, fh, ensure_ascii=False, indent=1, sort_keys=True)
    return sum(v["grid_size"] for v in led.values())


def run_grid(uni: str, data: dict, db: sqlite3.Connection, run_tag: str) -> pd.DataFrame:
    price_src, spec_name, cap, kinds = UNIVERSES[uni]
    spec = SPECS[spec_name]
    split, _ = split_for(uni, data)
    rows = []
    for fam, kind, grid in _families(uni):
        bars = _bars_for(fam, kind, data)
        for prm in grid:
            units = _signal(fam, bars, prm, data)
            coefs = units.attrs.get("coefs")
            pos = engine.size_contracts(units, bars, spec, cap, **SIZING.get(uni, {}))
            res = engine.run(bars, pos, spec, cap)
            m_is, m_oos = engine.metrics(res, end=pd.Timestamp(split) - pd.Timedelta(days=1)), engine.metrics(res, start=split)
            r = res["daily"]["ret"]
            r_is = r[r.index < split]
            rows.append({"universe": uni, "family": fam, "kind": kind, "params": prm, "key": str(sorted(prm.items())),
                         "is_sharpe": m_is.get("Sharpe", np.nan), "is_trades": m_is.get("交易數", 0),
                         "daily_sr_is": r_is.mean() / r_is.std() if r_is.std() > 0 else np.nan,
                         "m_is": m_is, "m_oos": m_oos, "ret": r, "pos": pos, "bars": bars, "res": res, "coefs": coefs})
            db.execute("INSERT INTO runs VALUES (?,?,?,?,?,?,?,?)",
                       (run_tag, datetime.now(timezone.utc).isoformat(timespec="seconds"), uni, fam,
                        json.dumps(prm), json.dumps(m_is, default=float), json.dumps(m_oos, default=float), spec_name))
        log.info("  %s %-16s %d 組", uni, fam, len(grid))
    db.commit()
    return pd.DataFrame(rows)


def _clean(o):
    """遞迴把 NaN / inf / numpy 型別轉成 JSON 可接受的值。"""
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def _series(s: pd.Series, nd=2) -> dict:
    return {"t": [d.strftime("%Y-%m-%d") for d in s.index], "v": [None if not np.isfinite(x) else round(float(x), nd) for x in s.values]}


def run(n_perm: int = 500):
    os.makedirs(OUT, exist_ok=True)
    db = sqlite3.connect(os.path.join(OUT, "runs.sqlite"))
    db.execute("CREATE TABLE IF NOT EXISTS runs (run_tag, ts, universe, family, params, metrics_is, metrics_oos, instrument)")
    run_tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    datas = {}
    for u in UNIVERSES:
        try:
            datas[u] = load_universe(u)
        except FileNotFoundError as e:
            log.warning("略過 %s：沒有資料（%s）", u, e)
    grids = {u: run_grid(u, datas[u], db, run_tag) for u in datas}
    allg = pd.concat(grids.values(), ignore_index=True)
    from . import risk
    PORT_SPEC = ["H11 risk_parity monthly lb60 budget15 is-best-of " + ",".join(risk.SHARED_FAMILIES) + " @ " + ",".join(risk.PORT_MARKETS)]
    n_trials = update_ledger(allg, extra=[("PORTFOLIO", "risk_parity", PORT_SPEC)])   # 累計（含過去各週 AI 加入的網格）
    log.info("本次 %d 組；累計試驗次數 N = %d", len(allg), n_trials)
    status = {u: dict(zip(("split", "years"), split_for(u, datas[u]))) for u in datas}
    # Deflated Sharpe 的「試驗間 Sharpe 變異數」只用可驗收（數據 ≥ MIN_YEARS）的試驗估計：
    # 不到 3 年的探索網格（例如 0.12 年的 1 分 K）Sharpe 起伏極大，混進來會把運氣門檻撐到年化 ~2.8，
    # 讓多重檢定失去意義。試驗次數 N 仍然計入全部（含探索），所以這不會放寬「試越多門檻越高」的原則。
    comparable = [u for u in datas if status[u]["years"] >= MIN_YEARS_FOR_ACCEPTANCE]
    var_sr = float(allg[allg["universe"].isin(comparable)]["daily_sr_is"].var())
    log.info("試驗間 Sharpe 變異數以 %s 的 %d 組估計（排除探索網格 %d 組）", "、".join(comparable),
             int(allg["universe"].isin(comparable).sum()), int((~allg["universe"].isin(comparable)).sum()))

    candidates, leaderboard = [], []
    for (uni, fam), g in allg.groupby(["universe", "family"], sort=False):
        explore = status[uni]["years"] < MIN_YEARS_FOR_ACCEPTANCE
        ok = g[g["is_trades"] >= (10 if explore else 30)]
        best = ok.loc[ok["is_sharpe"].idxmax()] if len(ok) and ok["is_sharpe"].notna().any() else None
        leaderboard.append({"universe": uni, "family": fam, "grid": len(g), "best_params": best["params"] if best is not None else None,
                            "best_is_sharpe": float(best["is_sharpe"]) if best is not None else None,
                            "median_is_sharpe": float(g["is_sharpe"].median()), "share_positive": float((g["is_sharpe"] > 0).mean())})
        if best is not None and (explore or best["is_sharpe"] >= 0.3):
            candidates.append((uni, fam, best, g, explore))

    price_src_map = {u: v[0] for u, v in UNIVERSES.items()}
    reports = []
    for uni, fam, best, g, explore in candidates:
        spec = SPECS[UNIVERSES[uni][1]]
        cap = UNIVERSES[uni][2]
        if explore:
            reports.append(_candidate_report(uni, fam, best, best["res"], [], _explore_extra(best["res"]), spec, cap,
                                             datas[uni], price_src_map[uni], explore=status[uni]))
            log.info("  探索 %s %-16s %s（數據 %.2f 年，不做驗收）", uni, fam, best["params"], status[uni]["years"])
            continue
        ctx = {"bars": best["bars"], "pos": best["pos"], "spec": spec, "capital": cap, "split": status[uni]["split"],
               "params": best["params"], "grid": PARAM_GRIDS[fam],
               "grid_is_sr": dict(zip(g["key"], g["is_sharpe"])),
               "grid_returns": dict(zip(g["key"], g["ret"])), "grid_trades": dict(zip(g["key"], g["is_trades"])),
               "n_trials": n_trials, "var_sr_daily": var_sr, "n_perm": n_perm}
        checks, extra = validate.run_checks(ctx)
        passed = sum(c["passed"] for c in checks)
        res = best["res"]
        log.info("  驗證 %s %-16s %s → %d/7", uni, fam, best["params"], passed)
        reports.append(_candidate_report(uni, fam, best, res, checks, extra, spec, cap, datas[uni], price_src_map[uni]))

    comparison = market_comparison(allg, datas, reports)

    def _cost2(row):
        spec = SPECS[UNIVERSES[row["universe"]][1]]
        return engine.run(row["bars"], row["pos"], spec, UNIVERSES[row["universe"]][2], with_trades=False, cost_mult=2.0)["daily"]["ret"]
    portfolio = risk.build_portfolio(allg, SPLIT, n_trials, var_sr, cost2_fn=_cost2)
    log.info("H11 組合 %s：槓桿 %.2f，%d/8，OOS 回撤 %.1f%%", [c["universe"] + ":" + c["family"] for c in portfolio["components"]],
             portfolio["k"], portfolio["passed"], 100 * portfolio["metrics"]["OOS"]["最大回撤"])
    from .chips import FORMULAS as CHIP_FORMULAS, chip_factors
    chip_all = chip_factors(pd.DatetimeIndex(datas["TX→TMF"]["session"]["date"].unique()), use_institutional=True)
    chip_fac = factors.evaluate_chips(chip_all, datas["TX→TMF"]["session"], SPLIT, CHIP_FORMULAS)
    fcorr = factors.correlation(factors.compute(datas["TX→TMF"]["daily"], datas["TX→TMF"]["nq"]),
                                chip_factors(pd.DatetimeIndex(datas["TX→TMF"]["session"]["date"].unique())))
    fac = factors.evaluate(factors.compute(datas["TX→TMF"]["daily"], datas["TX→TMF"]["nq"]), datas["TX→TMF"]["daily"], SPLIT)
    out = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "run_tag": run_tag, "split": SPLIT,
        "n_trials": n_trials, "n_this_run": len(allg), "status": status, "var_sr_from": comparable,
        "min_years_for_acceptance": MIN_YEARS_FOR_ACCEPTANCE,
        "intraday": {u: {"from": str(pd.to_datetime(datas[u]["intraday"]["date"]).min().date()),
                         "to": str(pd.to_datetime(datas[u]["intraday"]["date"]).max().date()), "bars": len(datas[u]["intraday"])}
                     for u in datas if "intraday" in datas[u]},
        "data": {"TX": {"from": str(datas["TX→TMF"]["daily"].index.min().date()), "to": str(datas["TX→TMF"]["daily"].index.max().date()),
                        "bars": len(datas["TX→TMF"]["daily"]), "sessions": len(datas["TX→TMF"]["session"])},
                 "NQ": {"from": str(datas["NQ→MNQ"]["daily"].index.min().date()), "to": str(datas["NQ→MNQ"]["daily"].index.max().date()),
                        "bars": len(datas["NQ→MNQ"]["daily"])}},
        "specs": {k: vars(v) for k, v in SPECS.items()},
        "universes": {u: {"price": v[0], "instrument": v[1], "capital": v[2]} for u, v in UNIVERSES.items()},
        "leaderboard": leaderboard,
        "factors": fac.reset_index().rename(columns={"index": "factor"}).replace({np.nan: None}).to_dict("records"),
        "factor_corr": fcorr,
        "chip_factors": chip_fac.reset_index().rename(columns={"index": "factor"}).replace({np.nan: None}).to_dict("records"),
        "candidates": reports, "descriptions": DESCRIPTIONS, "comparison": comparison, "portfolio": portfolio,
        "risk_budget": risk.BUDGET,
    }
    path = os.path.join(OUT, "report.json")
    with open(path, "w") as fh:
        json.dump(_clean(out), fh, ensure_ascii=False, allow_nan=False)      # NaN/inf 不是合法 JSON → 轉成 null
    log.info("報告 → %s（%d 個候選）", path, len(reports))
    return out


COMPARE = ("TX→TMF", "NQ→MNQ", "BTC→BTCUSDT", "ETH→ETHUSDT")


def _ret_stats(r: pd.Series) -> dict:
    """日報酬（佔初始資金、不複利）→ Sharpe、年化報酬、最大回撤。"""
    r = r.dropna()
    if len(r) < 20 or r.std() == 0:
        return {}
    ppy = len(r) / max((r.index.max() - r.index.min()).days / 365.25, 1e-9)
    cum = r.cumsum()
    return {"Sharpe": r.mean() / r.std() * np.sqrt(ppy), "年化報酬": r.mean() * ppy, "最大回撤": (cum - cum.cummax()).min()}


def market_comparison(allg: pd.DataFrame, datas: dict, reports: list) -> dict:
    """同一套日 K 策略在台指、NQ、BTC、ETH 的比較：每個市場各自只用樣本內選參數，比較樣本外（同一切點）。
    買進持有 = 1 倍名目多單；加密貨幣的買進持有也扣資金費率（等於拿著永續多單不動）。"""
    passed = {(c["universe"], c["family"]): c["passed"] for c in reports if not c.get("explore")}
    unis = [u for u in COMPARE if u in datas]
    bench = {}
    for u in unis:
        d = datas[u]["daily"]
        r = d["raw_close"].pct_change()
        if "funding" in d:
            r = r - d["funding"]
        r.index = pd.to_datetime(d["date"]).values
        bench[u] = {"IS": _ret_stats(r[r.index < SPLIT]), "OOS": _ret_stats(r[r.index >= SPLIT]), "全期": _ret_stats(r)}
    fams = [f for f in allg[allg["universe"].isin(unis)]["family"].unique()
            if all(((allg["universe"] == u) & (allg["family"] == f)).any() for u in unis if UNIVERSES[u][0] in CRYPTO)]
    rows = []
    for f in fams:
        row = {"family": f, "markets": {}}
        for u in unis:
            g = allg[(allg["universe"] == u) & (allg["family"] == f) & (allg["is_trades"] >= 30)]
            if not len(g) or g["is_sharpe"].isna().all():
                continue
            b = g.loc[g["is_sharpe"].idxmax()]
            m_full = engine.metrics(b["res"])
            row["markets"][u] = {"params": b["params"], "IS": _pick(b["m_is"]), "OOS": _pick(b["m_oos"]), "全期": _pick(m_full),
                                 "passed": passed.get((u, f)), "validated": (u, f) in passed}
        rows.append(row)
    return {"universes": unis, "split": SPLIT, "benchmark": bench, "families": rows,
            "periods": {u: [str(pd.to_datetime(datas[u]["daily"]["date"]).min().date()),
                            str(pd.to_datetime(datas[u]["daily"]["date"]).max().date())] for u in unis}}


def _pick(m: dict) -> dict:
    return {k: m.get(k) for k in ("Sharpe", "年化報酬", "最大回撤", "交易數", "勝率", "持倉時間比例", "成本佔毛利")}


def _explore_extra(res) -> dict:
    r = res["daily"]["ret"]
    return {"walk_forward": pd.Series(dtype=float), "null_sharpes": np.array([]), "bootstrap": {},
            "yearly": r.groupby(r.index.to_period("M").astype(str)).sum()}


def _candidate_report(uni, fam, best, res, checks, extra, spec, cap, data, price_src, explore=None) -> dict:
    d = res["daily"]
    cum = d["pnl"].cumsum() / cap
    dd = cum - cum.cummax()
    if "daily" in data:
        px = data["daily"]["raw_close"]
    else:
        px = data["intraday"].groupby("date")["raw_close"].last()
    bench = (px.pct_change().fillna(0)).reindex(d.index).fillna(0).cumsum()      # 1 倍名目的買進持有（不複利）
    tr = res["trades"].copy()
    bars = best["bars"]
    if len(tr):
        tr["entry_date"] = [str(pd.Timestamp(bars["date"].iloc[i]).date()) for i in tr["entry_i"]]
        tr["exit_date"] = [str(pd.Timestamp(bars["date"].iloc[min(i, len(bars) - 1)]).date()) for i in tr["exit_i"]]
    keep = ["side", "entry", "exit", "entry_date", "exit_date", "qty", "entry_price", "exit_price", "bars", "points",
            "pnl", "cost", "mfe_points", "mae_points"]
    m_full = engine.metrics(res)
    wf = extra["walk_forward"]
    from . import risk
    rr = risk.risk_report(d["ret"], (explore or {}).get("split") or SPLIT)
    rdd = risk.comp_dd_series(d["ret"])
    return {
        "id": f"{uni}|{fam}", "universe": uni, "family": fam, "params": best["params"], "kind": best["kind"],
        "instrument": spec.symbol, "capital": cap, "currency": spec.currency, "description": DESCRIPTIONS[fam],
        "metrics": {"IS": best["m_is"], "OOS": best["m_oos"], "全期": m_full},
        "checks": checks, "passed": sum(c["passed"] for c in checks),
        "accepted": bool(checks) and all(c["passed"] for c in checks), "explore": explore,
        "equity": {"t": [x.strftime("%Y-%m-%d") for x in d.index], "cum": [round(float(x), 5) for x in cum.values],
                   "dd": [round(float(x), 5) for x in dd.values], "bench": [round(float(x), 5) for x in bench.values]},
        "price": _series(px.reindex(d.index).ffill(), 2),
        "trades": tr[keep].round(2).to_dict("records") if len(tr) else [],
        "yearly": {str(k): round(float(v), 5) for k, v in extra["yearly"].items()},
        "walk_forward": {"t": [x.strftime("%Y-%m-%d") for x in wf.index], "cum": [round(float(x), 5) for x in wf.cumsum().values]},
        "null_sharpes": [round(float(x), 3) for x in extra["null_sharpes"] if np.isfinite(x)],
        "bootstrap": extra["bootstrap"],
        "weights": __import__("futures.strategies", fromlist=["weight_diagnostics"]).weight_diagnostics(best.get("coefs")),
        "risk": rr, "dd_comp": [round(float(x), 5) for x in rdd.values],
    }
