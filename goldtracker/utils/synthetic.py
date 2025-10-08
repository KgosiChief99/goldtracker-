from __future__ import annotations

import pandas as pd
import numpy as np


def generate_synthetic_ohlcv(start: str = "2025-01-01", periods: int = 200, freq: str = "1h", seed: int = 42, drift: float = 0.0) -> pd.DataFrame:
    """Generate a deterministic OHLCV DataFrame for tests.

    Args:
        start: ISO start date string
        periods: number of periods to generate
    freq: pandas frequency string (e.g., '1h', '5T')
        seed: RNG seed for determinism
        drift: additive drift per step to bias trend (positive -> upward trend)

    Returns:
        pd.DataFrame with columns: datetime, open, high, low, close, volume
    """
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start=start, periods=periods, freq=freq)

    # create a random walk with optional drift
    price = 1000.0
    closes = []
    for _ in range(periods):
        step = rng.normal(loc=drift, scale=1.0)
        price = max(0.1, price + step)
        closes.append(price)

    closes = np.array(closes)
    # make opens equal previous close
    opens = np.concatenate(([closes[0]], closes[:-1]))

    # highs and lows are small variations around the high of open/close
    highs = np.maximum(opens, closes) + rng.uniform(0.0, 1.0, size=periods)
    lows = np.minimum(opens, closes) - rng.uniform(0.0, 1.0, size=periods)

    volume = (rng.integers(100, 1000, size=periods)).astype(float)

    df = pd.DataFrame({
        "datetime": idx,
        "open": opens,
        "high": highs,
        "low": lows,
        "close": closes,
        "volume": volume,
    })

    return df
