"""初始設定：所有可調參數集中於此，方便做敏感度測試。"""
from __future__ import annotations

import logging
import random
from dataclasses import dataclass, field, asdict

import numpy as np


@dataclass
class Config:
    # ---------- 數據 ----------
    source: str = "binance_archive"    # "binance_archive"（含已下架，回測用）| "binance"（REST，僅現存幣，實盤訊號用）| "synthetic"
    quote: str = "USDT"
    n_symbols: int = 40                # REST 模式：以「現在」24h 成交額取前 N 名（有倖存者偏差，僅適合實盤）
    archive_base: str = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
    archive_workers: int = 16
    archive_max_symbols: int = 0       # >0 時只抓前 N 個（除錯用）
    ticker_reuse_gap: int = 7          # 同代號停牌超過 N 天後再出現 → 視為不同資產
    n_synthetic: int = 80              # 合成數據的候選幣數（含會下架的）
    start: str = "2021-01-01"
    end: str | None = None             # None = 到今天
    cache_dir: str = "data_cache"
    spot_base_url: str = "https://api.binance.com"
    futures_base_url: str = "https://fapi.binance.com"

    # ---------- 股票池（幣池）過濾 ----------
    min_history: int = 90              # 上市未滿 N 天不納入（避免新幣異常波動）
    min_dollar_vol: float = 5e6        # 20 日平均成交額門檻 (USDT)
    min_vol: float = 0.005             # 60 日日波動 < 0.5% 視為掛鉤資產（新穩定幣等），排除於幣池
    universe_mode: str = "pit"         # "pit"：每個時點用「當時」成交額排名；"survivor"：用今天還活著的前 N 名（舊做法，僅供量化偏差）
    universe_size: int = 40            # 每期幣池取前 N 名（依 30 日平均成交額）
    universe_reconstitute: str = "ME"  # 幣池每月重組一次（月底排名，次月生效），降低換手
    short_requires_perp: bool = True   # 只能放空「當時」有永續合約的幣
    delist_exit_cost: float = 0.02     # 持倉幣被下架時的強制出場滑價（佔該部位比例）

    # ---------- 標籤 / 模型 ----------
    horizon: int = 3                   # 預測未來 H 日報酬
    train_window: int = 365            # 滾動訓練窗口（日）
    retrain_every: int = 21            # 每 N 日重新訓練
    alphas: tuple = (1.0, 10.0, 100.0, 1e3, 1e4, 1e5, 1e6)
    model_type: str = "ridge"          # "ridge" | "ew_sign"（等權重，方向由訓練窗 IC 決定）| "ew_prior"（等權重，方向依因子定義的先驗）
    drop_correlated: bool = True       # 刪除高相關因子（只用樣本內數據判定）
    corr_threshold: float = 0.7        # 平均橫截面 rank 相關 |ρ| ≥ 此值視為重複，保留 IS |ICIR| 較高者
    is_ratio: float = 0.6              # 前 60% 為樣本內 (IS)，其餘為樣本外 (OOS)

    # ---------- 組合（多空不對稱） ----------
    rebalance_every: int = 3
    exec_lag: int = 1                  # 訊號在 t 日收盤算出，t+lag 日收盤成交
    long_quantile: float = 0.20        # 多頭：預測前 20%
    short_quantile: float = 0.10       # 空頭：預測後 10%（更集中）
    long_gross: float = 1.0            # 多頭總曝險
    short_gross: float = 0.5           # 空頭總曝險（不對稱：小幣做空成本高、軋空風險大）
    short_liquidity_pct: float = 0.5   # 空頭只從流動性前 50% 的幣中挑
    max_weight: float = 0.15           # 單一幣種權重上限
    signal_smoothing: int = 3          # 預測值 EMA 平滑天數，降低換手
    hold_buffer: float = 0.15          # 緩衝帶：已持有者只要仍在 前(quantile+buffer) 就續抱
    trade_rate: float = 0.5            # 部分調倉：每次只往目標權重移動 50%
    min_trade: float = 0.005           # 單一幣種權重變動 < 0.5% 不交易
    portfolio_method: str = "rank"     # "rank"：分位數選幣（原做法）| "optimizer"：考慮成本的最佳化（降換手）
    tc_mult: float = 1.0               # 最佳化器的成本厭惡倍數：越大越不願交易
    ic_lookback: int = 180             # 最佳化器用「過去 N 日已實現 IC」估計預期報酬的強度
    ic_floor: float = 0.01             # IC 估計下限（避免 IC≈0 時除以零；IC 低時不交易帶自動變寬）
    ic_prior: float = 0.05             # 歷史 IC 不足時的預設值
    beta_hedge: str = "btc"            # "btc"（預設，市場中性的風險設計）| "none"：用 BTC 永續對沖組合的淨 beta
    hedge_symbol: str = "BTCUSDT"
    hedge_beta_window: int = 60        # 各幣對 BTC 的滾動 beta 窗口（日）
    hedge_beta_shrink: float = 0.3     # beta 往 1 收縮的比例（山寨幣 beta 估計雜訊大）
    hedge_ratio: float = 1.0           # 對沖比例：1.0 = 完全中和對 BTC 的 beta

    # ---------- 成本 ----------
    capital: float = 1_000_000         # 用於衝擊成本估計的資金規模 (USDT)
    fee_bps: float = 5.0               # 單邊手續費（taker）
    half_spread_bps: float = 2.0       # 半個買賣價差
    impact_coef: float = 0.1           # 衝擊成本 = coef * sqrt(交易額 / ADV)
    default_funding_bps_day: float = 3.0  # 保留參數：資金費率抓取失敗時的保守估計（目前無永續者以現貨持有、費率為 0）

    # ---------- 鎖箱期（lock-box） ----------
    lockbox_start: str | None = "2026-11-30"  # 此日（含）之後的數據，所有研究模式都看不到；只有 lockbox 模式能打開
    lockbox_min_days: int = 180        # 鎖箱期至少累積 N 天才允許打開
    lockbox_dir: str = "lockbox"

    # ---------- 穩健性 ----------
    n_trials_extra: int = 30           # 研究過程中「手動」試過但未記錄於掃描的設定數（誠實申報，影響 DSR）

    seed: int = 42
    out_dir: str = "output"

    def to_dict(self) -> dict:
        return asdict(self)


def setup(cfg: Config) -> None:
    """初始函數：固定亂數種子、設定 log 格式。"""
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
