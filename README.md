# 加密貨幣多因子量化模型

```
cq/
  config.py      初始設定（所有參數）+ setup()（亂數種子、logging）
  archive.py     Binance 歷史數據庫（data.binance.vision，含已下架幣）：S3 列表、zip 解析、代號重複使用拆分、現貨↔永續代號對應
  data.py        Binance API 串接（現貨K線、永續資金費率、分頁/限流/重試/快取）、合成數據、清洗、動態幣池
  factors.py     18 個因子；IS 內刪除高相關因子（|ρ|≥0.7 保留 |ICIR| 較高者）（動量/反轉/波動/偏態/beta/流動性/量價/資金費率）、MAD 去極值 + z-score、rank-gauss 標籤
  model.py       walk-forward（滾動窗 + purge 防洩漏）：Ridge / 等權重（IC 定方向）/ 等權重（先驗方向）、IS 內選 alpha、rank IC
  portfolio.py   交易訊號判斷：EMA 平滑、多空不對稱、緩衝帶、權重上限；成本感知最佳化器（portfolio_method=optimizer）
  monitor.py     每日健康檢查（數據新鮮度、幣池、曝險、權重上限、紀錄一致性、程式碼版本；不含績效）
  paper.py       紙上交易記錄（只追加、不覆寫）
  costdata.py    真實交易成本：抓 order book 記錄半價差/深度/滑價，與回測成本模型比較
  decision.py    事先寫定的決策規則 → 鎖箱決定、實盤升降級、停損停機
  lockbox.py     候選登記（IS 選擇、凍結設定/α/因子、程式碼雜湊、成功標準）與鎖箱期評估（每次打開都記錄）
  turnover.py    降換手實驗：rank 參數組合 vs 最佳化器成本厭惡倍數，只用 IS 挑選
  backtest.py    權重漂移、手續費 + 價差 + √衝擊成本、資金費率、部分調倉、下架處理
  evaluation.py  Sharpe/回撤/換手/成本拖累、IC/ICIR、分層報酬、單因子 IC、圖表
  pipeline.py    共用流程：因子 → Ridge → 訊號 → 回測
  diagnostics.py 診斷：多空腿歸因（回歸 beta/alpha）、流動性三分組 IC 與 alpha、可放空性、限制拆解（成本/資金費率/空頭限制/多空對稱）
  robustness.py  參數敏感度掃描、逐年/市況 IC、係數符號一致性、因子相關、IC 衰減、block bootstrap、PSR/DSR、Newey-West alpha
  exchange.py    交易所連線：Binance 現貨／永續（HMAC 簽名、冪等查單）＋ 模擬交易所（測試與 dry-run）
  execution.py   執行層：風控、停機、下單計畫（永續優先、無永續走現貨）、分批限價＋追價、有價格上限的 IOC、成交紀錄
main.py          backtest / signal 兩種模式
```

## 使用
```bash
pip install -r requirements.txt
python main.py backtest                            # 歷史數據庫（含已下架幣）回測
python main.py hedge                               # BTC 永續 beta 對沖 vs 不對沖 → hedge.md/png
python main.py register                            # 登記 H=20 候選並設定鎖箱期 → lockbox/registration.json
python main.py signal --registered                 # 紙上交易：登記候選的最新目標部位
python main.py paper                               # 紙上交易記錄（只追加）→ paper/*.csv
python main.py health                              # 最新健康檢查，有失敗則非零結束
python -m pytest                                   # 防前視偏差測試（需 pip install -r requirements-dev.txt）
python main.py snapshot                            # 抓 order book → costdata/（排程每天 4 次）
python main.py costs                               # 實測成本 vs 回測成本模型 → output/costs.md
python main.py lockbox                             # 鎖箱期滿 180 天後評估一次
python main.py turnover                            # 降換手實驗 → turnover.md/png
python main.py backtest --set horizon=10           # 用 --set 覆寫任一 Config 參數
python main.py diagnose                            # 預測能力在哪裡、為什麼賺不到 → diagnostics.md/png
python main.py bias                                # 比較 point-in-time 幣池 vs 倖存者幣池 → output/report.md, report.png
python main.py backtest --source synthetic        # 無網路驗證流程
python main.py robust                             # 穩健性報告 → output/robustness.md, robustness.png, param_sweep.csv
python main.py signal   --source binance          # 最新目標權重 + 下單單（dry-run）
BINANCE_API_KEY=... BINANCE_API_SECRET=... python main.py signal --execute   # 測試網送單
# --live 才會連正式網（請先充分驗證）
```

## 防偏差設計
- 因子只用 t 日收盤前資訊；t 日訊號於 t+1 收盤成交（`exec_lag`）
- 標籤重疊 → 訓練集 purge `horizon+exec_lag` 天；ICIR/t 值用非重疊取樣
- Ridge α 只用樣本內選；樣本外不參與任何選擇

## 倖存者偏差處理
- **數據**：預設 `--source binance_archive`，從 data.binance.vision 抓所有曾上架的 USDT 現貨（約 700 個，含已下架）；REST 來源只含現存幣種，僅用於 `signal` 實盤
- **幣池**：每月底依當時 30 日平均成交額取前 `universe_size` 名，次月生效；之後才下架的幣在下架前照樣會被選入
- **標籤**：持有期間內下架者，以最後價格 ×(1 − `delist_exit_cost`) 計算報酬，不從訓練集丟掉
- **回測**：持倉幣下架時以最後價格強制平倉，另扣 `delist_exit_cost`
- **放空**：只能空「當時」已有永續合約的幣（依資金費率歷史判斷；含 1000PEPE、LUNA2 這類代號對應）
- **清洗**：只剔除隔天就反轉的尖刺，保留 LUNA 這類真實崩盤
- **代號重複使用**：同代號停牌超過 7 天後再出現，視為不同資產（例：LUNAUSDT~1 = 舊 LUNA，LUNAUSDT = Terra 2.0）
- 已知限制：代幣遷移（如 MATIC→POL）會被當成下架加新上市，多扣一次出場成本

## 穩健性檢驗（`robust` 模式）
- 參數掃描一次只動一個參數，**只看樣本內**；基準值是最高、而且鄰近值掉到一半以下的話，判定為「尖峰」（過擬合警訊）
- DSR 的試驗次數 N = 掃描組數 + α 候選數 + `Config.n_trials_extra`。研究時手動試過的設定請誠實填進 `n_trials_extra`
- 判讀門檻：OOS bootstrap Sharpe 2.5% 分位 > 0、DSR > 0.95、Newey-West alpha t 值 > 2、係數符號一致性 ≥ 70%

## 模型對照與因子篩選
- `backtest` 報告內含「模型對照」：主模型 vs 不刪相關因子的 Ridge vs 兩種等權重合成，同一切點、同一組合規則
- 等權重基準的代表依 **IS Sharpe** 選出，再比 OOS，避免用 OOS 挑基準
- `Config.model_type` 可直接切成 `ew_sign` / `ew_prior`；`drop_correlated=False` 關閉因子刪除
- `signal` 模式會沿用回測在 IS 選出的 α 與因子清單（`output/summary.json`）

## 成本感知最佳化器（實驗性，預設關閉）
- 預期報酬 μ = IC × σ_H × z（IC 用過去 180 日已實現 IC 的事前估計）；成本 κ = tc_mult ×（手續費 + 價差 + 衝擊）
- 每個幣有封閉解（軟閾值不交易帶），多空兩側各以二分法滿足總曝險
- 真實數據結果：IS 換手 33x → 8x、Sharpe -0.31 → 1.11，但 **OOS 選幣 alpha 大幅衰減、淨 Sharpe 轉負**，因此未設為預設
- 已知問題：最佳化器沒有 beta 中性約束（OOS beta 約 0.1–0.25）

## BTC 永續 beta 對沖（預設開啟；`--set beta_hedge=none` 關閉）
- 每次調倉估計各幣對 BTC 的 60 日滾動 beta（往 1 收縮 30%），以 BTC 永續部位抵銷組合淨 beta；`signal` 模式同樣適用
- 對沖部位不受單一權重上限與多空預算限制，回測中照常付手續費、衝擊與資金費率；調倉時一次到位
- 預設開啟是風險設計上的選擇（策略目標是市場中性），不是因為 OOS 績效較好
- 注意：`diagnose` 的多空腿歸因會把 BTC 對沖部位算進空頭腿（回測另有 `btc_w`、`btc_gross` 欄位可單獨查看）
- 真實數據：對沖後對 BTC 的 beta 全部降到約 0；IS（BTC 上漲期）Sharpe 全部下降、OOS（下跌期）全部上升 —— 這是方向性曝險被移除的預期結果，不是 alpha

## 候選登記與鎖箱期
- **為什麼從未來開始**：2025-01 之後的 OOS 已被反覆查看，歷史上沒有乾淨的區段；鎖箱期從 **2026-11-30** 起，所有研究模式（backtest/robust/…）自動看不到這之後的數據
- **登記候選 `h20_lowfreq`**：H=20、訊號平滑 5 日、BTC 對沖；在事先宣告的 6 組（調倉 5/10/20 日 × rank/最佳化器）中只用 IS 淨 Sharpe 選出，α 與因子清單一併凍結
- **成功標準（事先寫定）**：淨 Sharpe > 0、平均 IC > 0.05、換手 ≤ IS×1.5、最大回撤 ≤ IS×1.5
- **防竄改**：`lockbox/registration.json` 存設定雜湊與程式碼雜湊並 commit；`lockbox` 模式一律用登記設定、忽略命令列覆寫，未滿 180 天拒絕打開，每次打開記錄在 `openings.json`
- **紙上交易**：GitHub Actions（`.github/workflows/paper-trading.yml`）每天 06:17 UTC 執行（10:17 UTC 備援；並檢查成本快照排程 30 小時內有成功紀錄） `python main.py paper`，並把 `paper/` 的新紀錄 commit 回 repo；也可在 Actions 頁面手動觸發
  - `daily.csv` 鎖箱期每日模擬損益（NAV 以鎖箱起點 = 1）、`targets.csv` 每期目標權重、`orders.csv` 模擬下單、`runs.csv` 每次執行紀錄、`discrepancies.csv` 重算與既有紀錄不一致處
  - 只追加、不覆寫；重算結果若與既有紀錄不同（數據回補或程式修改），只記錄差異
  - 執行時刻意不印績效。**鎖箱打開前請不要依據這些檔案的績效調整策略**
  - 程式碼雜湊只涵蓋影響策略結果的模組（config/data/archive/factors/model/portfolio/backtest/pipeline）；改到它們，`runs.csv` 會標記 `code_changed_since_registration`

## 幣池排除項目
- 穩定幣、法幣（含 2025 起的 USDE、RLUSD、U 等）、黃金代幣（PAXG、XAUT），以及 60 日波動 < 0.5% 的掛鉤資產
- 已知未處理：代幣化股票（例如 CRCLB）目前仍可能入池

## 防前視偏差測試（`tests/test_no_lookahead.py`）
- 把某日 T 之後的價格、成交額、資金費率打亂（上市/下架/缺口時間不變），檢查 T 以前的清洗後數據、幣池、全部因子、BTC beta、特徵、預測、目標權重、回測損益**完全不變**
- 涵蓋 rank、登記候選形態（H=20＋最佳化器）、等權重模型、不對沖四種設定；另有反向檢查（標籤本來就該受未來影響）
- 兩個針對清洗步驟的專門測試：尖刺過濾不可用隔天報酬、缺口補值不可取決於之後是否恢復交易
- `.github/workflows/tests.yml`：程式碼有變動就自動執行

## 每日健康檢查
- 紙上交易每天執行後檢查 16 項運作狀態，結果追加到 `paper/health.csv`；任何一項失敗，Actions 執行標記失敗並寄信通知
- 刻意**不檢查任何報酬或績效**，看了不會污染鎖箱期
- 重算與既有紀錄的不一致只在第一次出現時示警（記入 `paper/discrepancies.csv`）

## 登記後的修正（`lockbox/amendments.json`）
- 鎖箱期開始後不重新登記；修正 bug 時記錄日期、內容、發現方式、對鎖箱前數據量測的影響、修正後的程式碼雜湊
- 紙上交易與鎖箱評估把這些雜湊視為核准版本；原始登記保持不動
- 2026-12-01：數據清洗兩處前視偏差（尖刺過濾、缺口補值）改為只用當天以前資訊；整段淨 Sharpe 1.0384 → 1.0382

## 真實交易成本記錄（`costdata/`）
- `.github/workflows/cost-snapshots.yml` 每天 4 次（另會檢查紙上交易排程 30 小時內有成功執行）（23:53、05:53、11:53、17:53 UTC；23:53 最接近策略的收盤成交時點）抓 24h 成交額 ≥ 500 萬 USDT 的前 150 個交易對的 order book（現貨與永續各一份），每次 3 輪、間隔 20 秒
- 每筆記錄：中價、半價差、中價 ±10/25/50 bps 內深度、市價單 1 萬/5 萬/15 萬 USDT 的吃單滑價
- 現貨優先用 Binance 行情專用端點 `data-api.binance.vision`；端點連線狀況記在 `costdata/log.csv`。全部失敗時排程標記失敗並通知
- `python main.py costs` 依流動性三分組比較「實測滑價」與「回測模型（半價差 2 bps + 0.1·√(交易額/24h 成交額)）」，實測/模型 > 1 表示回測低估成本
- 限制：只看前 100 檔掛單；看不到冰山單與隱藏流動性；模型的 ADV 在回測用 20 日均值，這裡用 24h 成交額近似

## 下單模組（`cq/exchange.py`、`cq/execution.py`）
- **流程**：停機檢查（`live/KILL`）→ 日內虧損檢查（權益較當日起始跌超過 5% → 全部平倉並停機）→ 權重風控 → 下單計畫 → 分批執行 → `live/executions.csv`
- **權重風控**（違反就拒絕整次調倉，不會偷偷截斷）：多頭 ≤ 1.05、空頭 ≤ 0.55（不含對沖）、單一幣種 ≤ 15.5%、|對沖| ≤ 1.5、單次換手 ≤ 1.5（從空倉建倉時不檢查）、單一幣種單筆 ≤ 權益 20%（對沖部位用 ±1.5）
- **市場分配**：有永續合約 → 永續；沒有 → 現貨（只能做多）
- **執行**：分 3 批、間隔 60 秒；每批先在買一/賣一掛 post-only 被動單，10 秒未成交就撤單依最新報價追價（2 次）；最後一批用 IOC，價格上限為買賣價再加 30 bps。**從不使用市價單**；最後仍未成交的量記為缺口（PARTIAL / UNFILLED）
- **冪等**：每張子單有唯一 clientOrderId（時間＋隨機碼）；送單時網路錯誤，先用 clientOrderId 查詢，確定沒送出才重送
- **減倉**：永續縮減部位時加 reduceOnly；先賣後買，先釋放保證金
- **安全**：預設測試網；正式網需 `--live` 且環境變數 `CQ_LIVE_CONFIRM=yes`；金鑰只從環境變數讀（`BINANCE_API_KEY/SECRET`，現貨可另設 `BINANCE_SPOT_API_KEY/SECRET`）
- **用法**：`signal --registered` 用模擬交易所完整 dry-run；加 `--execute` 送到測試網；`signal --flatten` 緊急全部平倉並停機（確認原因後刪除 `live/KILL` 才能恢復）
- **測試**：`tests/test_execution.py` 16 項，全部用模擬交易所（取整、風控、現貨不可放空、計畫、被動成交、IOC 價格上限、部分成交、網路錯誤後不重複下單、現貨/永續分流、日內虧損停機與平倉、緊急平倉、clientOrderId 唯一）
- **尚未驗證**：真實測試網連線（本環境與 GitHub Actions 都連不到 Binance 下單端點），請在自己的電腦用測試網金鑰執行 `signal --registered --execute`

## 鎖箱決策規則（`lockbox/decision_rules.md`、`.json`）
- 2026-12-01 寫定（鎖箱期才 1 天、未看任何損益）；鎖箱打開後不得修改
- `lockbox` 模式打開時直接依規則輸出決定：上線試行（10% 或 5% 計畫資金）或不上線（訊號失效／無法變現／換手或回撤超出預期），並記錄規則檔雜湊
- 實盤分 4 階段（10% → 30% → 60% → 100%，每階段至少 90 天），升級需實盤 Sharpe、實際成本、與紙上交易的追蹤、成交率全部達標
- 停損：單日 −5% 與自高點回撤 −35.5% 自動平倉停機（門檻由下單模組直接讀規則檔）；回撤 −23.7% 自動警示降級

---
# 台指期（大台／小台／微台）與 NQ 研究框架（`futures/`）

```
futures/
  specs.py       商品規格與成本：每點價值、跳動點、手續費、期交稅（十萬分之二）、滑價、保證金比例
  data.py        期交所每日行情（各月份、日盤/夜盤；一次查一個月、原始檔快取）、主力合約、比例法後復權、
                 session K / 日 K、Yahoo NQ（日線 2000 起、60 分 K 近 2 年，自動丟掉未收盤的 K）、自備 CSV 匯入
  engine.py      回測引擎：部位只用前一根資訊、開盤成交；跳空歸舊部位；換月續抱扣兩次成本；
                 調整後點數換回實際點數；逐筆交易（反手精確拆帳、MFE/MAE）；績效指標
  strategies.py  8 個策略家族＋事先宣告的參數網格（均線、通道突破、動量、RSI、布林、夜盤效應、夜盤回補、美股領先）
  factors.py     15 個因子與時間序列 IC 評估（IS/OOS）
  validate.py    七大過度擬合驗證（樣本外、Walk-forward、參數高原、成本×2、子期間、隨機對照、Deflated Sharpe）＋ bootstrap
  research.py    自主研究流程：網格 → 只用 IS 選參數 → 七大驗證 → 正式驗收 → results/futures/report.json、runs.sqlite
web/index.html   研究結果網頁：資金曲線、進出場點位、交易明細、驗證欄、逐年報酬、walk-forward、隨機對照、因子庫
```

```bash
python -m futures research        # 下載/更新資料 → 全部回測 → 驗證 → 報告（約 1 分鐘，首次下載約 4 分鐘）
python -m pytest tests/test_futures_engine.py
```

- 資料來源需要網路可連 `www.taifex.com.tw` 與 `query1.finance.yahoo.com`
- 期交所「盤後」列的交易日期 D 是 D 日日盤**之前**的夜盤（前一日 15:00 → D 日 05:00），已用接縫價差驗證
- 研究期間：樣本內至 2021-12-31，樣本外 2022-01-01 起；夜盤策略從 2017-05-15（夜盤開始）起算

## AI 自動化研究工作流

| 層 | 執行者 | 頻率 | 內容 |
|---|---|---|---|
| 數據 | GitHub Actions `market-data.yml` | 每天（18:23、07:23 台北） | 期交所逐筆 → 1 分 K（大台/小台/微台）、NQ 60/5 分 K，存進 `marketdata/`；超過 7 天沒新數據就失敗通知 |
| AI 研究 | Claude 排程任務 | 每週一 | 依 `futures/AI_RESEARCH.md`：先寫假設（最多 2 個、每個 ≤ 12 組參數）再實作 → 測試 → 研究 → 更新網頁 → 開 PR |
| 把關 | GitHub Actions `tests.yml` ＋ 擁有者 | 每個 PR | 防前視測試自動涵蓋新策略；AI 的程式要擁有者合併才進 main |

- `futures/research_log.md`：研究日誌，只追加，失敗的假設也要記
- `futures/trials_ledger.json`：累計試驗紀錄，多重檢定的 N 只增不減
- 分 K 滿 3 年前只做探索、不驗收；達到 7/7 的策略只代表「值得前瞻驗證」，不代表可以交易
- 研究網頁：https://claude.ai/artifact/AQCxPRPd8S8E4YZ7LxwxR6

## 券商歷史分 K（元富／台新 API）
- `tools/masterlink_kbars.py`：在你自己的 **Windows** 電腦執行，用 `tech_analysis_api_v2` 回補歷史 1/3/5 分 K（訂閱 SMA，取回補結果附帶的 K 線），帳密以隱藏輸入、不存檔
- 匯出的 CSV 放到 `marketdata/broker/`；`futures/intraday.py` 的 `load_broker_1m` 依期交所交易日曆標記日盤／夜盤與交易日（15:00 後的夜盤屬下一個交易日）
- 研究流程自動合併券商長歷史與期交所近期 1 分 K；滿 3 年即進入正式驗收
