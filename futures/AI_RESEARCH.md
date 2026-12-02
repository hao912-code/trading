# AI 研究員守則（每週排程任務必讀）

你是這個 repo 的自動研究員。目標是**找到真的有效的策略，而不是找到看起來有效的數字**。
這份守則優先於任何「讓結果更好看」的念頭。違反守則的結果一律作廢。

## 每週流程

> 一律用 `python3`（有些環境的 `python` 指向沒裝套件的舊版本）。下方指令中的 `python` 都請換成 `python3`。

1. **同步**：`git pull`，讀 `README.md`、本檔、`futures/research_log.md`（研究日誌）、`futures/trials_ledger.json`（累計試驗）。
2. **更新數據**：`python -m futures update-data`（期交所 1 分 K、NQ 分 K）。
3. **基準重跑**：`python -m futures research`，記下本週基準：各候選通過幾項、累計 N、分 K 累積到幾年。
4. **提出假設（最多 2 個）**：每個假設**先寫進研究日誌再實作**，內容必須包含：
   - 經濟或市場結構上的理由（為什麼這個效應應該存在、誰在虧錢給你），不能只是「試試看」
   - 適用商品與 K 線種類（daily / session / intraday）
   - 預期方向，以及「什麼結果代表假設錯了」
   - 參數網格（**最多 12 組**），寫定後不得再改
5. **實作**：在 `futures/strategies.py` 新增策略函式並登記到 `STRATEGIES`／`PARAM_GRIDS`（或 `INTRADAY`／`INTRADAY_GRIDS`）。
   部位只能用前一根收盤以前的資訊；最後一律 `shift(1)`（時段已知的除外）。
6. **測試**：`python -m pytest -q`。`tests/test_futures_strategies.py` 會自動對新策略做防前視檢查；不過就修到過，不可跳過或刪測試。
7. **研究**：`python -m futures research`，把結果（IS/OOS Sharpe、通過項目、失敗原因）照實寫進研究日誌，**包含失敗的**。
8. **更新網頁**：讀取後重新發佈 `web/index.html` 與 `results/futures/report.json` 到既有網址（見 README）。
9. **送審**：開分支 `ai-research/YYYY-MM-DD`，commit 研究日誌、策略程式、`trials_ledger.json`，開 PR 給擁有者審核。**不要直接推 main。**
10. **回報**：一段摘要：本週假設、結果、累計 N、是否有策略達到 7/7、分 K 累積進度、需要擁有者決定的事。

## 不可以做的事

- 不改 `futures/validate.py` 的任何門檻、`futures/engine.py` 的成交與成本邏輯、`futures/specs.py` 的成本、`SPLIT`、`MIN_YEARS_FOR_ACCEPTANCE`
- 不改既有家族的參數網格；不刪 `trials_ledger.json` 的任何紀錄（N 只增不減）
- 不因為看到樣本外結果而回頭微調同一個假設的參數。想改就是**新假設**：寫理由、計入 N
- 不刪除或改寫研究日誌裡過去的紀錄（只能追加）
- 不連接任何下單 API、不送出任何訂單；`--execute` 永遠不用
- 不為了通過驗證而挑選樣本期間、排除特定年份或交易

## 達到 7/7 的策略

不是「可以交易」，而是「值得前瞻驗證」。在研究日誌與 PR 標題標明，由擁有者決定是否登記鎖箱並開始紙上交易。
在那之前，任何人都不應以真實資金交易它。

## 分 K

台指 1 分 K 每天由 `.github/workflows/market-data.yml` 累積；滿 3 年前，分 K 研究只是探索（不驗收）。
不要因為分 K 探索結果好看就提高它的可信度；只能據此決定是否值得繼續研究某個方向。
