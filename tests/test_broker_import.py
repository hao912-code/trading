"""券商分 K 匯入：夜盤日期歸屬（15:00 後屬下一個交易日、跨假日）、與期交所數據合併。"""
import pandas as pd

from futures.intraday import assign_sessions

TD = pd.DatetimeIndex(["2026-01-29", "2026-01-30", "2026-02-02", "2026-02-03"])   # 1/31、2/1 週末


def bars(times):
    idx = pd.to_datetime(times)
    return pd.DataFrame({"open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 1.0}, index=idx)


def test_session_and_trade_date():
    out = assign_sessions(bars(["2026-01-29 08:45", "2026-01-29 13:44", "2026-01-29 15:00",
                                "2026-01-30 04:59", "2026-01-30 15:00", "2026-01-31 04:59"]), TD)
    assert list(out["session"]) == ["day", "day", "night", "night", "night", "night"]
    # 週五 15:00 的夜盤與週六清晨都屬下週一（2/2）
    assert list(out["trade_date"]) == ["2026-01-29", "2026-01-29", "2026-01-30", "2026-01-30", "2026-02-02", "2026-02-02"]


def test_beyond_calendar_dropped():
    out = assign_sessions(bars(["2026-02-03 15:00"]), TD)      # 之後沒有交易日 → 無法歸屬，丟掉
    assert out.empty
