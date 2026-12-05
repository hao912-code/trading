"""用元富／台新的技術分析 API（tech_analysis_api_v2）下載歷史分 K，存成研究系統可讀的 CSV。

在你自己的 Windows 電腦執行（API 內含 .NET DLL，只能在 Windows 上跑）：
    pip install pythonnet tech_analysis_api_v2-0.0.7-py3-none-win_amd64.whl pandas
    python masterlink_kbars.py --prod <商品代號> --nk 1 --begin 20200101 --out TX_1m.csv

- 帳號與密碼用隱藏輸入，不會存檔或印出；不要把密碼寫進指令、程式或設定檔
- 原理：API 沒有直接下載 K 線的函式，但訂閱指標並指定起始日時會先「回補」歷史，每一筆回補結果都附帶完整 K 線；
  這裡訂閱最簡單的 SMA，只取它附帶的 K 線（開高低收量），不用指標本身
- 商品代號請用你在台新／元富看盤軟體裡看到的期貨代號（例如大台近月）；不確定時先用短期間（--begin 最近一週）試
- 能回補到多早由券商決定；先跑一次看輸出的「最早一根」，再決定要不要調整 --begin
"""
from __future__ import annotations

import argparse
import csv
import getpass
import sys
import threading
import time

from tech_analysis_api_v2.api import TechAnalysis
from tech_analysis_api_v2.model import eNK_Kind, eTA_Type

connected = threading.Event()
done = threading.Event()
bars: list[dict] = []
live: list[dict] = []


def _row(k) -> dict:
    return {"date_raw": str(k.Date), "time_raw": str(k.TimeSn_Dply), "time_sn": str(k.TimeSn), "prod": str(k.Product),
            "open": float(k.OPrice), "high": float(k.HPrice), "low": float(k.LPrice), "close": float(k.CPrice),
            "volume": float(k.Quantity), "cum_volume": float(k.Volume)}


def OnDigitalSSOEvent(ok, msg):
    print(f"[驗證] {'成功' if ok else '失敗'} {msg}")


def OnTAConnStuEvent(ok):
    print(f"[連線] {'成功' if ok else '失敗'}")
    if ok:
        connected.set()


def OnUpdate(ta_type, pre, last):
    if last is not None and getattr(last, "KBar", None) is not None:
        live.append(_row(last.KBar))


def OnRcvDone(ta_type, result):
    for x in result:
        if getattr(x, "KBar", None) is not None:
            bars.append(_row(x.KBar))
    print(f"[回補] 收到 {len(result)} 筆")
    done.set()


def to_datetime(date_raw: str, time_raw: str) -> str:
    """Date（YYYYMMDD）＋ TimeSn_Dply（HHMM 或 HHMMSS）→ 'YYYY-MM-DD HH:MM:SS'。格式若不同，原始欄位都有保留。"""
    d = date_raw.replace("/", "").replace("-", "")[:8]
    t = time_raw.split(".")[0]
    t = t.zfill(4) if len(t) <= 4 else t.zfill(6)
    hh, mm, ss = t[:2], t[2:4], (t[4:6] if len(t) == 6 else "00")
    return f"{d[:4]}-{d[4:6]}-{d[6:8]} {hh}:{mm}:{ss}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prod", required=True, help="商品代號（看盤軟體裡的期貨代號）")
    ap.add_argument("--nk", default="1", choices=["1", "3", "5", "day"], help="K 線週期：1/3/5 分或日 K")
    ap.add_argument("--begin", required=True, help="回補起始日 YYYYMMDD")
    ap.add_argument("--out", required=True, help="輸出 CSV 路徑")
    ap.add_argument("--timeout", type=int, default=600, help="等待回補的秒數上限")
    a = ap.parse_args()

    user = input("帳號：").strip()
    pwd = getpass.getpass("密碼（輸入時不會顯示）：")
    ta = TechAnalysis(OnDigitalSSOEvent, OnTAConnStuEvent, OnUpdate, OnRcvDone)
    ta.Login(user, pwd)
    del pwd
    if not connected.wait(60):
        sys.exit("連線逾時：請確認帳密、網路，以及帳戶是否已開通 API")

    nk = {"1": eNK_Kind.K_1m, "3": eNK_Kind.K_3m, "5": eNK_Kind.K_5m, "day": eNK_Kind.DAY}[a.nk]
    cfg = TechAnalysis.get_k_setting(a.prod, eTA_Type.SMA, nk, a.begin)
    ta.SubTA(cfg)
    if not done.wait(a.timeout):
        print("等待回補逾時，先存下已收到的部分")
    time.sleep(2)
    ta.UnSubTA(cfg)

    rows = bars + [r for r in live if r not in bars]
    if not rows:
        sys.exit("沒有收到任何 K 線：請確認商品代號，或把 --begin 改成最近幾天試試")
    for r in rows:
        r["datetime"] = to_datetime(r["date_raw"], r["time_raw"])
    rows.sort(key=lambda r: r["datetime"])
    cols = ["datetime", "open", "high", "low", "close", "volume", "prod", "date_raw", "time_raw", "time_sn", "cum_volume"]
    with open(a.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: r[c] for c in cols})
    print(f"完成：{len(rows)} 根 K 線，最早 {rows[0]['datetime']}，最晚 {rows[-1]['datetime']} → {a.out}")
    print("請檢查開頭幾行的 datetime 是否正確（夜盤日期歸屬、時間格式），再把 CSV 上傳或放進 repo 的 marketdata/broker/")


if __name__ == "__main__":
    main()
