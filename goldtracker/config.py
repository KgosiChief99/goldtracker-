"""Configuration for GoldTracker.

This file contains runtime defaults and strategy parameters. Agents should
read and update these values rather than hardcoding parameters elsewhere.
"""

DEFAULTS = {
    "symbols": ["GC=F"],
    "cash": 10_000.0,
    "data": {
        "source": "yfinance",
        "interval": "1h",
        "limit": 500,
        # higher timeframe used for trend confirmation
        "htf_interval": "4h",
    },
    "strategies": {
        "sma": {"enabled": True, "sma_short": 10, "sma_long": 30, "sma20_window": 20},
        "rsi": {"enabled": True, "window": 14},
        "macd": {"enabled": True, "fast": 12, "slow": 26, "signal": 9},
        "bollinger": {"enabled": True, "window": 20, "num_std": 2},
    },
    # Confirmation settings
    "confirmation": {
        "use_htf": True,
        # how many HTF bars of agreement required (1 = latest bar)
        "htf_bars": 1,
        # which confirmation methods to evaluate on HTF (order matters for majority)
        "methods": ["sma"],
        # when multiple methods are provided, require at least this fraction (0-1) to agree
        "majority_threshold": 0.5,
        # loose confirmation options (used by bollinger/macd)
        "loose": {
            "bollinger_use_mid": True,
            "macd_allow_positive_hist": False
        },
        # ATR confirmation: require HTF ATR/CLOSE < atr_max_pct (e.g., 0.03 = 3%)
        "atr_max_pct": 0.03,
    },
}

