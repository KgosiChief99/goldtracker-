from __future__ import annotations

import os
import time
from typing import Optional
import logging
import pandas as pd

logger = logging.getLogger(__name__)

# Allow CI to opt-out of MT5 initialization by setting this env var to a truthy value
# e.g. GOLDTRACKER_CI_SKIP_MT5=1 or 'true'. When set, MT5 paths will fall back to yfinance.
_SKIP_MT5 = str(os.getenv("GOLDTRACKER_CI_SKIP_MT5", "")).lower() in ("1", "true", "yes")

try:
    import yfinance as yf
except Exception:
    yf = None

try:
    import MetaTrader5 as mt5
except Exception:
    mt5 = None


def fetch_data(symbol: str,
               source: str = "yfinance",
               interval: str = "1h",
               limit: int = 500,
               retries: int = 2,
               start: Optional[str] = None,
               end: Optional[str] = None) -> pd.DataFrame:
    """Fetch OHLCV data for `symbol` from either yfinance or MetaTrader5.

    Args:
        symbol: ticker string, e.g. 'GC=F' or 'XAUUSD'
        source: 'yfinance' or 'mt5'
        interval: timeframe (e.g. '1h', '1d', '1m')
        limit: maximum rows to return
        retries: retry attempts on failure
        start: optional ISO date string for historical start (e.g. '2023-01-01')
        end: optional ISO date string for historical end (e.g. '2023-02-01')

    Returns an empty DataFrame with the expected columns when no data is found.
    """
    source = source.lower()

    # If CI requests skipping MT5, transparently fall back to yfinance to avoid initializing MT5
    if source in ("mt5", "metatrader5") and _SKIP_MT5:
        logger.warning("GOLDTRACKER_CI_SKIP_MT5 is set — skipping MT5 initialization and falling back to yfinance.")
        source = "yfinance"

    if source == "yfinance":
        if yf is None:
            raise RuntimeError("yfinance is not installed. Install with: pip install yfinance")

        last_exc: Optional[Exception] = None
        for attempt in range(retries + 1):
            try:
                # If explicit dates are provided, use period covering range; otherwise use a default period
                if start is not None and end is not None:
                    df = yf.download(tickers=symbol, start=start, end=end, interval=interval, progress=False, threads=False)
                else:
                    period = "30d"
                    df = yf.download(tickers=symbol, period=period, interval=interval, progress=False, threads=False)

                if df is None or df.empty:
                    return pd.DataFrame(columns=["datetime", "open", "high", "low", "close", "volume"])  # empty

                # Normalize column names: yfinance may return MultiIndex columns (tuples).
                df.columns = ["_".join(map(str, c)) if isinstance(c, tuple) else str(c) for c in df.columns]
                df = df.rename(columns={c: c.lower() for c in df.columns})
                df = df.reset_index()

                # normalize datetime column name
                if "date" in df.columns and "datetime" not in df.columns:
                    df = df.rename(columns={"date": "datetime"})
                elif "datetime" not in df.columns:
                    df = df.rename(columns={df.columns[0]: "datetime"})
                df["datetime"] = pd.to_datetime(df["datetime"], utc=True, errors="coerce")

                # Map required OHLCV columns robustly (accept variations like 'adj close')
                required = {"open": None, "high": None, "low": None, "close": None, "volume": None}
                for col in df.columns:
                    lc = col.lower()
                    for key in list(required.keys()):
                        if required[key] is None and (lc == key or key in lc):
                            required[key] = col

                # Populate canonical columns, or set as NA when missing
                for key, colname in required.items():
                    if colname is None:
                        df[key] = pd.NA
                    else:
                        df[key] = df[colname]

                df = df[["datetime", "open", "high", "low", "close", "volume"]].copy()
                return df.tail(limit)
            except Exception as e:
                last_exc = e
                time.sleep(min(5, 1 + attempt))
        raise RuntimeError(f"Failed to fetch data for {symbol}: {last_exc}")

    elif source == "mt5" or source == "metatrader5":
        if mt5 is None:
            raise RuntimeError("MetaTrader5 Python package not available. Install with: pip install MetaTrader5")

        # Map simple string intervals to MT5 timeframe constants
        timeframe_map = {
            "1m": getattr(mt5, "TIMEFRAME_M1", None),
            "5m": getattr(mt5, "TIMEFRAME_M5", None),
            "15m": getattr(mt5, "TIMEFRAME_M15", None),
            "30m": getattr(mt5, "TIMEFRAME_M30", None),
            "1h": getattr(mt5, "TIMEFRAME_H1", None),
            "4h": getattr(mt5, "TIMEFRAME_H4", None),
            "1d": getattr(mt5, "TIMEFRAME_D1", None),
        }
        tf = timeframe_map.get(interval)
        if tf is None:
            raise ValueError(f"Unsupported interval for MT5: {interval}")

        if not mt5.initialize():
            raise RuntimeError(f"MT5 initialize failed: {mt5.last_error()}")

        # If the user provided start/end use copy_rates_range, otherwise use copy_rates_from_pos
        last_exc = None
        for attempt in range(retries + 1):
            try:
                if start is not None and end is not None:
                    # parse dates to struct_time or timestamp
                    start_ts = pd.to_datetime(start).to_pydatetime()
                    end_ts = pd.to_datetime(end).to_pydatetime()
                    rates = mt5.copy_rates_range(symbol, tf, start_ts, end_ts)
                else:
                    rates = mt5.copy_rates_from_pos(symbol, tf, 0, limit)

                if rates is None or len(rates) == 0:
                    raise RuntimeError("MT5 returned no data")

                df = pd.DataFrame(rates)
                # mt5 returns 'time' as seconds since epoch
                if "time" in df.columns:
                    df["datetime"] = pd.to_datetime(df["time"], unit="s", utc=True)
                df = df.rename(columns={"tick_volume": "volume", "vol": "volume"})

                df = df.set_index("datetime")
                # ensure columns exist
                for req in ("open", "high", "low", "close", "volume"):
                    if req not in df.columns:
                        df[req] = pd.NA

                df = df[["open", "high", "low", "close", "volume"]].copy()
                df.reset_index(inplace=True)
                mt5.shutdown()
                return df.tail(limit)
            except Exception as e:
                last_exc = e
                time.sleep(min(5, 1 + attempt))
        mt5.shutdown()
        raise RuntimeError(f"Failed to fetch MT5 data for {symbol}: {last_exc}")

    else:
        raise ValueError("source must be 'yfinance' or 'mt5'")

def get_price_data(symbol: str, mode: str = "live", interval: str = "1h", limit: int = 500, retries: int = 3, backoff: float = 1.0) -> pd.DataFrame:
    """
    Fetch OHLCV price data for `symbol`.

    Args:
        symbol: ticker (e.g., "XAUUSD" or "GC=F").
        mode: "historical" uses yfinance, "live" uses MetaTrader5.
        interval: timeframe string like '1m','5m','15m','30m','1h','4h','1d'.
        limit: max number of rows to return.
        retries: number of retry attempts for network calls.
        backoff: base seconds to wait between retries (exponential).

    Returns:
        pd.DataFrame with columns: datetime, open, high, low, close, volume
        and datetime as pandas.DatetimeIndex (UTC if available).

    Raises:
        RuntimeError on missing dependencies or failed fetch.
    """
    interval = interval.lower()

    def _trim_and_rename(df: pd.DataFrame) -> pd.DataFrame:
        # normalize column names and return last `limit` rows
        mapping = {}
        cols = {c.lower(): c for c in df.columns}
        if "open" in cols:
            mapping[cols["open"]] = "open"
        if "high" in cols:
            mapping[cols["high"]] = "high"
        if "low" in cols:
            mapping[cols["low"]] = "low"
        if "close" in cols:
            mapping[cols["close"]] = "close"
        if "volume" in cols:
            mapping[cols["volume"]] = "volume"
        df = df.rename(columns=mapping)
        # ensure required columns exist
        for req in ("open", "high", "low", "close", "volume"):
            if req not in df.columns:
                df[req] = pd.NA
        df = df.tail(limit).copy()
        df.index.name = "datetime"
        df.reset_index(inplace=True)
        df["datetime"] = pd.to_datetime(df["datetime"], utc=True, errors="coerce")
        return df[["datetime", "open", "high", "low", "close", "volume"]]

    if mode == "historical":
        if yf is None:
            raise RuntimeError("yfinance is not available. Install with: pip install yfinance")
        # yfinance expects intervals like '1h' -> '60m'
        yf_interval = interval
        if interval.endswith("h"):
            yf_interval = f"{int(interval[:-1])}h"
        # Simple retry loop
        last_exc: Optional[Exception] = None
        for attempt in range(retries):
            try:
                # use period large enough then trim by limit
                period = f"{max(1, (limit // 24) + 1)}d"
                df = yf.download(tickers=symbol, period=period, interval=yf_interval, progress=False, threads=False)
                if df is None or df.empty:
                    raise RuntimeError("yfinance returned no data")
                # yfinance returns columns: Open, High, Low, Close, Volume
                return _trim_and_rename(df)
            except Exception as e:
                last_exc = e
                time.sleep(backoff * (2 ** attempt))
        raise RuntimeError(f"Failed to fetch historical data after {retries} attempts: {last_exc}")

    elif mode == "live":
        if mt5 is None:
            raise RuntimeError("MetaTrader5 Python package not available. Install with: pip install MetaTrader5")
        timeframe_map = {
            "1m": getattr(mt5, "TIMEFRAME_M1", None),
            "5m": getattr(mt5, "TIMEFRAME_M5", None),
            "15m": getattr(mt5, "TIMEFRAME_M15", None),
            "30m": getattr(mt5, "TIMEFRAME_M30", None),
            "1h": getattr(mt5, "TIMEFRAME_H1", None),
            "4h": getattr(mt5, "TIMEFRAME_H4", None),
            "1d": getattr(mt5, "TIMEFRAME_D1", None),
        }
        tf = timeframe_map.get(interval)
        if tf is None:
            raise ValueError(f"Unsupported interval for MT5: {interval}")

        if not mt5.initialize():
            raise RuntimeError(f"MT5 initialize failed: {mt5.last_error()}")

        last_exc = None
        for attempt in range(retries):
            try:
                rates = mt5.copy_rates_from_pos(symbol, tf, 0, limit)
                if rates is None or len(rates) == 0:
                    raise RuntimeError("MT5 returned no data")
                df = pd.DataFrame(rates)
                # mt5 returns 'time' as seconds since epoch
                if "time" in df.columns:
                    df["datetime"] = pd.to_datetime(df["time"], unit="s", utc=True)
                df = df.rename(columns={"tick_volume": "volume", "vol": "volume"})
                return _trim_and_rename(df.set_index("datetime"))
            except Exception as e:
                last_exc = e
                time.sleep(backoff * (2 ** attempt))
        mt5.shutdown()
        raise RuntimeError(f"Failed to fetch live data after {retries} attempts: {last_exc}")

    else:
        raise ValueError("mode must be 'historical' or 'live'")


if __name__ == "__main__":
    # Small smoke test: fetch a few rows from yfinance if available
    try:
        df_test = get_price_data("GC=F", mode="historical", interval="1h", limit=10)
        print(df_test.head())
    except Exception as e:
        print("Smoke test failed:", e)