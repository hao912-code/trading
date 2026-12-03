"""資料時點：日線日期必須用交易所當地日期，否則台股/外匯會被標早一天（前視偏差）。"""
import pandas as pd

from futures.data import label_daily, last_complete_day


def test_taipei_bar_labeled_with_taipei_date():
    # 2330.TW 2026-12-02 的日線：UTC 01:00（台北 09:00 開盤）
    ts = pd.DatetimeIndex([pd.Timestamp("2026-12-02 01:00", tz="UTC")])
    assert label_daily(ts, "Asia/Taipei")[0] == pd.Timestamp("2026-12-02")
    # 若誤用美東時間會變成 12/01 —— 這正是曾經造成 ADR 溢價前視偏差的錯誤
    assert label_daily(ts, "America/New_York")[0] == pd.Timestamp("2026-12-01")


def test_fx_and_us_labels():
    assert label_daily(pd.DatetimeIndex([pd.Timestamp("2026-12-02 00:00", tz="UTC")]), "Europe/London")[0] == pd.Timestamp("2026-12-02")
    assert label_daily(pd.DatetimeIndex([pd.Timestamp("2026-12-02 14:30", tz="UTC")]), "America/New_York")[0] == pd.Timestamp("2026-12-02")


def test_incomplete_today_dropped():
    now = pd.Timestamp("2026-12-02 03:00", tz="UTC")          # 台北 11:00，台股尚未收盤
    assert last_complete_day("Asia/Taipei", now) == pd.Timestamp("2026-12-01")
    now2 = pd.Timestamp("2026-12-02 07:00", tz="UTC")         # 台北 15:00，已收盤
    assert last_complete_day("Asia/Taipei", now2) == pd.Timestamp("2026-12-02")
    assert last_complete_day("Europe/London", now2) == pd.Timestamp("2026-12-01")   # 24 小時外匯：當日不算完整
