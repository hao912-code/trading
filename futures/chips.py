"""籌碼與跨市場數據：期交所大額交易人、P/C 比、三大法人（僅近 3 年），Yahoo 台積電 ADR、費半、匯率。

時點（防前視）：期交所籌碼在 D 日日盤收盤（13:45）後才公布，而 D+1 交易日的夜盤 D 日 15:00 就開盤，
→ D 日的籌碼只能用在 **D+1 日的日盤**（08:45 開盤）。美股與匯率用美國日期 D−1（含）以前的收盤，
台北時間 D 日清晨前已收盤，同樣用在 D 日日盤。

chip_factors() 回傳以台指「交易日 D」為索引的因子表：第 D 列 = 在 D 日日盤開盤前已知的資訊。
"""
from __future__ import annotations

import io
import logging
import os
import time
from datetime import date

import numpy as np
import pandas as pd
import requests

from .data import yahoo_bars, CACHE

log = logging.getLogger(__name__)
BASE = "https://www.taifex.com.tw/cht/3/"
UA = {"User-Agent": "Mozilla/5.0 (research script)"}
DIR = os.path.join(CACHE, "chips")


def _post_csv(s: requests.Session, endpoint: str, start: date, end: date, extra: dict | None = None) -> str:
    data = {"queryStartDate": start.strftime("%Y/%m/%d"), "queryEndDate": end.strftime("%Y/%m/%d"), **(extra or {})}
    for i in range(4):
        try:
            r = s.post(BASE + endpoint, data=data, timeout=90)
            r.raise_for_status()
            if r.content.lstrip().startswith(b"<"):
                return ""                                     # 錯誤頁 = 該期間無資料
            return r.content.decode("big5", errors="replace")
        except requests.RequestException as e:
            log.warning("%s %s failed (%s), retry", endpoint, start, e)
            time.sleep(3 * (i + 1))
    raise RuntimeError(f"{endpoint} {start} failed")


def _monthly(name: str, endpoint: str, start: str, transform=None, extra=None) -> pd.DataFrame:
    """逐月下載並快取（已結束的月份永久快取；當月每次重抓）。transform 可在存檔前先過濾，節省空間。"""
    os.makedirs(os.path.join(DIR, name), exist_ok=True)
    s = requests.Session()
    s.headers.update(UA)
    frames = []
    for p in pd.period_range(pd.Timestamp(start), pd.Timestamp(date.today()), freq="M"):
        path = os.path.join(DIR, name, f"{p}.csv")
        current = p == pd.Period(date.today(), freq="M")
        if os.path.exists(path) and not current:
            txt = open(path, encoding="utf-8").read()
        else:
            txt = _post_csv(s, endpoint, p.start_time.date(), p.end_time.date(), extra)
            if transform and txt:
                txt = transform(txt)
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(txt)
            time.sleep(1.5)                                   # 對期交所客氣一點（它偶爾回 520）
        if txt.strip():
            frames.append(pd.read_csv(io.StringIO(txt), dtype=str, index_col=False))
    df = pd.concat(frames, ignore_index=True)
    df.columns = [c.strip() for c in df.columns]
    return df


def _only_tx(txt: str) -> str:
    lines = txt.splitlines()
    keep = [l for l in lines[1:] if l.count(",") >= 2 and l.split(",")[1].strip() == "TX"]     # 略過空白行
    return "\n".join([lines[0]] + keep)


def large_traders(start: str = "2008-01-01") -> pd.DataFrame:
    """大額交易人未沖銷部位（臺股期貨，已換算成大台口數 TX+MTX/4+TMF/20）。
    回傳每日：近月與全月份 × 全體(0)/特定法人(1) 的前五大、前十大多空與全市場未平倉。"""
    df = _monthly("large_traders", "largeTraderFutDown", start, transform=_only_tx)
    df = df.rename(columns={"日期": "date", "到期月份(週別)": "expiry", "交易人類別": "who", "前五大交易人買方": "b5",
                            "前五大交易人賣方": "s5", "前十大交易人買方": "b10", "前十大交易人賣方": "s10",
                            "全市場未沖銷部位數": "oi"})
    df["date"] = pd.to_datetime(df["date"].str.strip())
    df["expiry"] = df["expiry"].str.strip()
    df["who"] = df["who"].str.strip()
    for c in ("b5", "s5", "b10", "s10", "oi"):
        df[c] = pd.to_numeric(df[c].str.strip(), errors="coerce")
    df["scope"] = np.where(df["expiry"] == "999999", "all", "near")
    near = df[df["scope"] == "near"].sort_values("expiry").groupby(["date", "who"]).head(1)   # 最近月份
    out = pd.concat([near, df[df["scope"] == "all"]])
    w = out.pivot_table(index="date", columns=["scope", "who"], values=["b5", "s5", "b10", "s10", "oi"])
    w.columns = [f"{v}_{sc}_{who}" for v, sc, who in w.columns]
    return w.sort_index()


def pc_ratio(start: str = "2008-01-01") -> pd.DataFrame:
    df = _monthly("pc_ratio", "pcRatioDown", start)
    df = df.rename(columns={"日期": "date", "賣權成交量": "put_vol", "買權成交量": "call_vol", "買賣權成交量比率%": "pc_vol",
                            "賣權未平倉量": "put_oi", "買權未平倉量": "call_oi", "買賣權未平倉量比率%": "pc_oi"})
    df["date"] = pd.to_datetime(df["date"].str.strip())
    for c in ("put_vol", "call_vol", "pc_vol", "put_oi", "call_oi", "pc_oi"):
        df[c] = pd.to_numeric(df[c].str.strip(), errors="coerce")
    return df.drop_duplicates("date").set_index("date").sort_index()[["put_vol", "call_vol", "pc_vol", "put_oi", "call_oi", "pc_oi"]]


def institutional(years: int = 3) -> pd.DataFrame:
    """三大法人臺股期貨未平倉（期交所只開放近 3 年）：外資、投信、自營商淨未平倉口數。"""
    os.makedirs(os.path.join(DIR, "institutional"), exist_ok=True)
    s = requests.Session()
    s.headers.update(UA)
    frames = []
    this = date.today().year
    for y in range(this - years, this + 1):
        path = os.path.join(DIR, "institutional", f"{y}.csv")
        if os.path.exists(path) and y < this:
            txt = open(path, encoding="utf-8").read()
        else:
            txt = _post_csv(s, "futContractsDateDown", date(y, 1, 1), min(date(y, 12, 31), date.today()), {"commodityId": "TXF"})
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(txt)
        if txt.strip():
            frames.append(pd.read_csv(io.StringIO(txt), dtype=str, index_col=False))
    df = pd.concat(frames, ignore_index=True)
    df.columns = [c.strip() for c in df.columns]
    df["date"] = pd.to_datetime(df["日期"].str.strip())
    df["who"] = df["身份別"].str.strip().map({"外資及陸資": "foreign", "外資": "foreign", "投信": "trust", "自營商": "dealer"})
    df["net_oi"] = pd.to_numeric(df["多空未平倉口數淨額"].str.strip(), errors="coerce")
    return df.pivot_table(index="date", columns="who", values="net_oi").add_prefix("inst_net_").sort_index()


def us_and_fx() -> pd.DataFrame:
    """台積電 ADR（TSM，1 ADR = 5 股）、台積電現股、費城半導體、美元兌台幣（Yahoo 日線）。"""
    out = {}
    for sym, name in (("TSM", "tsm"), ("2330.TW", "tw2330"), ("^SOX", "sox"), ("TWD=X", "usdtwd")):
        out[name] = yahoo_bars(sym, "1d")["close"]
    df = pd.DataFrame(out)
    # Yahoo 的 TWD=X 有壞點（例如單日 −1500%）。匯率不可能單日變動 5% 以上 →
    # 偏離「前後 5 日中位數」超過 5% 的視為壞點，改用前一個有效值（中位數本身不受單一壞點影響）
    fx = df["usdtwd"]
    med = fx.rolling(5, center=True, min_periods=3).median()
    bad = (fx / med - 1).abs() > 0.05
    if bad.any():
        log.info("USD/TWD：剔除 %d 個壞點", int(bad.sum()))
        df["usdtwd"] = fx.mask(bad).ffill()
    return df


def chip_factors(trade_dates: pd.DatetimeIndex, use_institutional: bool = False) -> pd.DataFrame:
    """以台指交易日 D 為索引；第 D 列只含 D 日日盤開盤前已知的資訊。"""
    td = pd.DatetimeIndex(sorted(trade_dates))
    f = pd.DataFrame(index=td)

    # --- 期交所籌碼：D−1 日收盤後公布 → 平移到下一個交易日 ---
    lt = large_traders().reindex(td).ffill(limit=3)
    net10_all = (lt["b10_all_0"] - lt["s10_all_0"]) / lt["oi_all_0"]          # 前十大全體淨部位 / 全市場未平倉
    net10_inst = (lt["b10_all_1"] - lt["s10_all_1"]) / lt["oi_all_1"]         # 前十大特定法人
    net5_near = (lt["b5_near_0"] - lt["s5_near_0"]) / lt["oi_near_0"]
    pc = pc_ratio().reindex(td).ffill(limit=3)
    chips = pd.DataFrame({
        "lt10_net": net10_all, "lt10_net_chg5": net10_all.diff(5),
        "lt10_inst_net": net10_inst, "lt10_inst_chg5": net10_inst.diff(5),
        "lt5_near_net": net5_near,
        "pc_oi": pc["pc_oi"], "pc_oi_chg5": pc["pc_oi"].diff(5), "pc_vol": pc["pc_vol"],
        "pc_vol_z20": (pc["pc_vol"] - pc["pc_vol"].rolling(20).mean()) / pc["pc_vol"].rolling(20).std(),
    }, index=td)
    if use_institutional:
        inst = institutional().reindex(td).ffill(limit=3)
        chips["inst_foreign_net"] = inst.get("inst_net_foreign")
        chips["inst_foreign_chg"] = inst.get("inst_net_foreign").diff()
    f = f.join(chips.shift(1))                                               # D−1 公布 → D 使用

    # --- 美股與匯率：只用美國日期 < D 的收盤 ---
    ux = us_and_fx()
    full = ux.reindex(pd.date_range(ux.index.min(), td.max())).ffill()
    prev = full.reindex(td - pd.Timedelta(days=1))
    prev.index = td
    prev2 = full.reindex(td - pd.Timedelta(days=2))
    prev2.index = td
    tw_prev = ux["tw2330"].dropna()
    tw_prev = tw_prev.reindex(pd.date_range(tw_prev.index.min(), td.max())).ffill().reindex(td - pd.Timedelta(days=1))
    tw_prev.index = td
    f["adr_premium"] = prev["tsm"] * prev["usdtwd"] / 5 / tw_prev - 1                   # ADR 溢價（含當晚美股表現）
    f["sox_ret"] = prev["sox"] / prev2["sox"] - 1
    f["tsm_ret"] = prev["tsm"] / prev2["tsm"] - 1
    f["twd_ret"] = -(prev["usdtwd"] / prev2["usdtwd"] - 1)                              # 台幣升值為正
    return f


FORMULAS = {
    "lt10_net": "前十大交易人（全體）全月份淨部位 ÷ 全市場未平倉",
    "lt10_net_chg5": "上式 5 日變化", "lt10_inst_net": "前十大特定法人淨部位 ÷ 特定法人全市場未平倉",
    "lt10_inst_chg5": "上式 5 日變化", "lt5_near_net": "前五大交易人近月淨部位 ÷ 近月未平倉",
    "pc_oi": "選擇權 Put/Call 未平倉比（%）", "pc_oi_chg5": "上式 5 日變化", "pc_vol": "Put/Call 成交量比（%）",
    "pc_vol_z20": "P/C 成交量比的 20 日 z 分數", "adr_premium": "台積電 ADR 溢價（ADR×匯率÷5 ÷ 現股 − 1）",
    "sox_ret": "費城半導體前一個美國交易日報酬", "tsm_ret": "TSM ADR 前一個美國交易日報酬", "twd_ret": "台幣前一日升值幅度",
    "inst_foreign_net": "外資臺股期貨淨未平倉口數", "inst_foreign_chg": "外資淨未平倉日變化",
}
