# 券商分 K

把 `tools/masterlink_kbars.py` 匯出的 CSV 放在這裡，檔名以商品開頭（例如 `TX_1m_2020.csv`、`TX_1m_2023.csv`），可以分段多個檔。
研究流程（`python -m futures research`）會自動讀取，並與期交所逐筆轉的 1 分 K 合併；同一分鐘兩邊都有時以期交所為準。
欄位：datetime（台北時間）, open, high, low, close, volume；其他欄位會保留但不使用。
