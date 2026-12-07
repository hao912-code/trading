"""商品規格與交易成本（數值可在此調整；手續費依各家券商不同，預設為常見零售水準）。"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Spec:
    symbol: str
    name: str
    currency: str
    point_value: float        # 每點價值
    tick: float               # 最小跳動點
    commission: float         # 單邊手續費（每口，幣別同 currency）
    tax_rate: float           # 交易稅（單邊，佔契約價值比例）
    slippage_ticks: float     # 單邊滑價（跳動點數）
    margin_rate: float        # 原始保證金約佔契約價值比例（用於槓桿與部位上限檢查）
    data_symbol: str          # 價格資料來源代號（小台、微台與大台追蹤同一指數，價格用大台的較長歷史）


SPECS = {
    "TX":  Spec("TX", "臺股期貨（大台）", "TWD", 200, 1, 60, 0.00002, 1.0, 0.075, "TX"),
    "MTX": Spec("MTX", "小型臺指（小台）", "TWD", 50, 1, 30, 0.00002, 1.0, 0.075, "TX"),
    "TMF": Spec("TMF", "微型臺指（微台）", "TWD", 10, 1, 12, 0.00002, 1.5, 0.075, "TX"),
    "NQ":  Spec("NQ", "Nasdaq-100 E-mini", "USD", 20, 0.25, 2.5, 0.0, 1.0, 0.08, "NQ"),
    "MNQ": Spec("MNQ", "Micro Nasdaq-100", "USD", 2, 0.25, 0.8, 0.0, 1.0, 0.08, "NQ"),
    # 加密貨幣 USDT 永續（Binance）：1「口」= 最小下單量（0.001 BTC / 0.01 ETH）。
    # 手續費是按名目比例收 → 借用 tax_rate 欄位：taker 0.05% ＋ 滑價約 0.01% = 單邊 0.06%。資金費率另由 bars["funding"] 計。
    "BTCP": Spec("BTCUSDT", "BTC USDT 永續", "USD", 0.001, 0.1, 0.0, 0.0006, 0.0, 0.10, "BTC"),
    "ETHP": Spec("ETHUSDT", "ETH USDT 永續", "USD", 0.01, 0.01, 0.0, 0.0006, 0.0, 0.10, "ETH"),
}


def cost_per_side(spec: Spec, price: float) -> float:
    """單邊每口成本（幣別同商品）：手續費 + 交易稅 + 滑價。"""
    return spec.commission + spec.tax_rate * price * spec.point_value + spec.slippage_ticks * spec.tick * spec.point_value
