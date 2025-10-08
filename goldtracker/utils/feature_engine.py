"""Feature engineering utilities: SMA and ATR implementations.
"""

from __future__ import annotations

import pandas as pd
import numpy as np


# Helper to get a column case-insensitively
def _col(df: pd.DataFrame, *names):
    for n in names:
        if n in df.columns:
            return df[n]
        if n.lower() in df.columns:
            return df[n.lower()]
        if n.upper() in df.columns:
            return df[n.upper()]
    raise KeyError(f"None of the columns {names} found in DataFrame")


def compute_features(df: pd.DataFrame, params: dict | None = None) -> pd.DataFrame:
    """Add simple indicators (SMA short/long and ATR) to the DataFrame.

    Expects df to contain columns: ['datetime','open','high','low','close','volume']
    Returns the DataFrame with added columns: 'sma_short','sma_long','atr'
    """
    df = df.copy()
    df = df.sort_values("datetime")
    df.set_index("datetime", inplace=True)
    # Read window params from config if provided
    sma_short_w = 10
    sma_long_w = 30
    sma20_w = 20
    rsi_w = 14
    if params is not None:
        s = params.get("strategies", {}).get("sma", {})
        sma_short_w = s.get("sma_short", sma_short_w)
        sma_long_w = s.get("sma_long", sma_long_w)
        sma20_w = s.get("sma20_window", sma20_w)
        rsi_w = params.get("strategies", {}).get("rsi", {}).get("window", rsi_w)

    # Historically these were simple moving averages (SMA). Per request,
    # use exponential moving averages (EMA) for the SMA strategy while
    # keeping the same column names for backward compatibility.
    df["sma_short"] = df["close"].ewm(span=sma_short_w, adjust=False).mean()
    df["sma_long"] = df["close"].ewm(span=sma_long_w, adjust=False).mean()
    # legacy/explicit 20-period SMA used by some strategies — now EMA under same name
    df["sma_20"] = df["close"].ewm(span=sma20_w, adjust=False).mean()
    # Also expose canonical lowercase EMA columns for clarity
    df["ema_20"] = df["close"].ewm(span=sma20_w, adjust=False).mean()
    df["ema_50"] = df["close"].ewm(span=50, adjust=False).mean()
    # Add longer trend filters for strategies expecting these columns
    df["sma_50"] = df["close"].ewm(span=50, adjust=False).mean()
    df["sma_200"] = df["close"].ewm(span=200, adjust=False).mean()

    # ATR (simple version)
    high_low = df["high"] - df["low"]
    high_close = (df["high"] - df["close"].shift()).abs()
    low_close = (df["low"] - df["close"].shift()).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df["atr"] = tr.rolling(window=14, min_periods=1).mean()

    # RSI (classic)
    delta = df["close"].diff()
    up = delta.clip(lower=0)
    down = -1 * delta.clip(upper=0)
    ma_up = up.rolling(window=rsi_w, min_periods=1).mean()
    ma_down = down.rolling(window=rsi_w, min_periods=1).mean()
    rs = ma_up / ma_down.replace(0, pd.NA)
    df["rsi_14"] = 100 - (100 / (1 + rs))

    # MACD
    macd_cfg = params.get("strategies", {}).get("macd", {}) if params else {}
    fast = macd_cfg.get("fast", 12)
    slow = macd_cfg.get("slow", 26)
    signal = macd_cfg.get("signal", 9)
    ema_fast = df["close"].ewm(span=fast, adjust=False).mean()
    ema_slow = df["close"].ewm(span=slow, adjust=False).mean()
    df["macd"] = ema_fast - ema_slow
    df["macd_signal"] = df["macd"].ewm(span=signal, adjust=False).mean()

    # Backwards-compatible uppercase aliases for some consumers/tests
    df["RSI_14"] = df["rsi_14"]

    # Bollinger Bands (20, 2)
    bb_cfg = params.get("strategies", {}).get("bollinger", {}) if params else {}
    bb_w = bb_cfg.get("window", 20)
    bb_std = bb_cfg.get("num_std", 2)
    mb = df["close"].rolling(window=bb_w, min_periods=1).mean()
    msd = df["close"].rolling(window=bb_w, min_periods=1).std()
    df["bb_mid"] = mb
    df["bb_upper"] = mb + bb_std * msd
    df["bb_lower"] = mb - bb_std * msd

    # Uppercase/backwards compatibility aliases
    df["MACD"] = df["macd"]
    df["MACD_Signal"] = df["macd_signal"]
    df["Bollinger_Upper"] = df["bb_upper"]
    df["Bollinger_Lower"] = df["bb_lower"]

    return df.reset_index()
def holder():
    pass

"""
 Write a function compute_indicators(df)
 It should calculate and add these columns to the DataFrame:
 RSI(14)
 MACD (macd, signal, hist)
 SMA_20, SMA_50
 EMA_20, EMA_50
 ATR_14
 Bollinger Bands (upper, lower)
 ICHIMOKU (tenkan, kijun, senkou_a, senkou_b, chikou)

    It should assume df has columns: datetime, open, high, low, close, volume
    It should return the modified DataFrame.
     Return the modified DataFrame. 



     

     
"""
import pandas as pd 
import numpy as np
def compute_sma(series: pd.Series, window: int) -> pd.Series:
    """Compute Simple Moving Average (SMA)."""
    return series.rolling(window=window).mean()
def compute_ema(series: pd.Series, window: int) -> pd.Series:
    """Compute Exponential Moving Average (EMA)."""
    return series.ewm(span=window, adjust=False).mean()
def compute_rsi(series: pd.Series, window: int) -> pd.Series:
    """Compute Relative Strength Index (RSI)."""
    delta = series.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    return rsi  
def compute_macd(series: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> tuple[pd.Series, pd.Series]:
    """Compute MACD and Signal line."""
    ema_fast = compute_ema(series, fast)
    ema_slow = compute_ema(series, slow)
    macd = ema_fast - ema_slow
    macd_signal = compute_ema(macd, signal)
    return macd, macd_signal    
def compute_atr(df: pd.DataFrame, window: int = 14) -> pd.Series:
    """Compute Average True Range (ATR)."""
    high = _col(df, 'high', 'High')
    low = _col(df, 'low', 'Low')
    close = _col(df, 'close', 'Close')
    high_low = high - low
    high_close = np.abs(high - close.shift())
    low_close = np.abs(low - close.shift())
    true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    # allow ATR to compute for short series (single-row) by setting min_periods=1
    atr = true_range.rolling(window=window, min_periods=1).mean()
    return atr  
def compute_bollinger_bands(series: pd.Series, window: int = 20, num_std: int = 2) -> tuple[pd.Series, pd.Series]:
    """Compute Bollinger Bands (upper and lower)."""
    sma = compute_sma(series, window)
    std = series.rolling(window=window).std()
    upper_band = sma + num_std * std
    lower_band = sma - num_std * std
    return upper_band, lower_band   
def compute_ichimoku(df: pd.DataFrame) -> pd.DataFrame:
    """Compute Ichimoku Cloud components."""
    high = _col(df, 'high', 'High')
    low = _col(df, 'low', 'Low')
    close = _col(df, 'close', 'Close')
    high_9 = high.rolling(window=9).max()
    low_9 = low.rolling(window=9).min()
    tenkan_sen = (high_9 + low_9) / 2
    high_26 = high.rolling(window=26).max()
    low_26 = low.rolling(window=26).min()
    kijun_sen = (high_26 + low_26) / 2

    senkou_a = ((tenkan_sen + kijun_sen) / 2).shift(26)

    high_52 = high.rolling(window=52).max()
    low_52 = low.rolling(window=52).min()
    senkou_b = ((high_52 + low_52) / 2).shift(26)

    chikou_span = close.shift(-26)

    ichimoku_df = pd.DataFrame({
        'tenkan_sen': tenkan_sen,
        'kijun_sen': kijun_sen,
        'senkou_a': senkou_a,
        'senkou_b': senkou_b,
        'chikou_span': chikou_span
    })
    return ichimoku_df
def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Compute various technical indicators and add them to the DataFrame."""
    df = df.copy()
    close = _col(df, 'close', 'Close')
    df['SMA_20'] = compute_sma(close, window=20)
    df['SMA_50'] = compute_sma(close, window=50)
    df['EMA_20'] = compute_ema(close, window=20)
    df['EMA_50'] = compute_ema(close, window=50)
    df['RSI_14'] = compute_rsi(close, window=14)
    macd, macd_signal = compute_macd(close)
    # provide both lowercase and uppercase for compatibility
    df['macd'] = macd
    df['macd_signal'] = macd_signal
    df['MACD'] = macd
    df['MACD_Signal'] = macd_signal
    df['ATR_14'] = compute_atr(df, window=14)
    # lowercase canonical alias
    df['atr'] = df['ATR_14']
    upper_band, lower_band = compute_bollinger_bands(close, window=20, num_std=2)
    df['Bollinger_Upper'] = upper_band
    df['Bollinger_Lower'] = lower_band
    ichimoku_df = compute_ichimoku(df)
    df = pd.concat([df, ichimoku_df], axis=1)
    return df


