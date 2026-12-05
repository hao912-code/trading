"""Binance 歷史數據：月檔延遲發布時，日檔必須補上中間缺的月份。"""
import pandas as pd

from cq.archive import daily_fill_months

T = pd.Timestamp


def test_month_roll_before_monthly_published():
    # 12/5：最新月檔仍是 10 月（11 月月檔還沒發布）→ 11、12 月都要用日檔補
    assert daily_fill_months(T("2026-10-01"), T("2026-12-05"), T("2026-12-05")) == [T("2026-11-01"), T("2026-12-01")]


def test_normal_mid_month():
    assert daily_fill_months(T("2026-10-01"), T("2026-11-20"), T("2026-11-20")) == [T("2026-11-01")]


def test_delisted_symbol_not_filled():
    assert daily_fill_months(T("2022-05-01"), T("2026-12-05"), T("2026-12-05")) == []
    assert daily_fill_months(None, T("2026-12-05"), T("2026-12-05")) == []


def test_historical_end_not_filled():
    assert daily_fill_months(T("2026-10-01"), T("2026-12-05"), T("2026-08-31")) == []
