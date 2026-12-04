"""Configuration constants for the 140 USDT (~1,000 RMB) Binance backtest lab."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATA_3YR_DIR = DATA_DIR / "3yr"
REPORTS_DIR = BASE_DIR / "reports"

# Capital & universe
INITIAL_CAPITAL_USDT = 140.0  # ~1,000 RMB experimental budget
SYMBOLS = [
    "BTCUSDT",
    "ETHUSDT",
    "SOLUSDT",
    "BNBUSDT",
    "XRPUSDT",
    "DOGEUSDT",
    "ADAUSDT",
    "AVAXUSDT",
    "LINKUSDT",
    "SUIUSDT",
    "ZECUSDT",
    "PAXGUSDT",
    "XLMUSDT",
    "FILUSDT",
]
VALIDATION_UNSEEN_SYMBOLS = [
    "DOTUSDT",
    "LTCUSDT",
    "UNIUSDT",
    "NEARUSDT",
    "ATOMUSDT",
    "TRXUSDT",
]

# Binance minimum notional constraints (USDT)
SPOT_MIN_NOTIONAL = {sym: 10.0 for sym in SYMBOLS + VALIDATION_UNSEEN_SYMBOLS}
PERP_MIN_NOTIONAL = {
    "BTCUSDT": 100.0,
    "ETHUSDT": 20.0,
    "SOLUSDT": 10.0,
    "BNBUSDT": 10.0,
    "XRPUSDT": 10.0,
    "DOGEUSDT": 10.0,
    "ADAUSDT": 10.0,
    "AVAXUSDT": 10.0,
    "LINKUSDT": 10.0,
    "SUIUSDT": 10.0,
    "ZECUSDT": 10.0,
    "PAXGUSDT": 10.0,
    "XLMUSDT": 10.0,
    "FILUSDT": 10.0,
    **{sym: 10.0 for sym in VALIDATION_UNSEEN_SYMBOLS},
}

# Realistic Binance fees + slippage
SPOT_FEE_RATE = 0.0010       # 0.10% per side
PERP_FEE_RATE = 0.0005       # 0.05% taker per side
PERP_MAKER_FEE_RATE = 0.0002 # 0.02% maker per side (limit TP orders)
SLIPPAGE_RATE = 0.0005       # 0.05% per side

# Historical lookback window
LOOKBACK_DAYS = 540
VALIDATION_LOOKBACK_DAYS = 1100
INTERVAL = "4h"
BARS_PER_DAY = 6
BARS_PER_YEAR = BARS_PER_DAY * 365  # 2190 bars/yr
FUNDING_PERIODS_PER_YEAR = 3 * 365  # 1095 8H settlements/yr
