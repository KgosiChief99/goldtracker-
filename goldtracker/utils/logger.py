"""Logging helpers for GoldTracker.

This module provides helpers to append signals/trades to CSV files and
to emit structured messages via the package logger configured in
``goldtracker.__init__``.
"""

from __future__ import annotations

from pathlib import Path
import pandas as pd
from typing import Optional

from goldtracker import logger as pkg_logger


LOGS_DIR = Path(__file__).resolve().parents[1] / "logs"
LOGS_DIR.mkdir(parents=True, exist_ok=True)
SIGNALS_PATH = LOGS_DIR / "signals.csv"
TRADES_PATH = LOGS_DIR / "trade_log.csv"


def log_signals(df: pd.DataFrame, *, to_csv: bool = True) -> None:
    """Append signals DataFrame to CSV and emit an INFO log message.

    Args:
        df: DataFrame of signals (will be copied).
        to_csv: if True, append to `goldtracker/logs/signals.csv`.
    """
    if df is None or df.empty:
        return
    df_out = df.copy()
    # Ensure datetime is tz-naive ISO for CSV
    if "datetime" in df_out.columns:
        df_out["datetime"] = pd.to_datetime(df_out["datetime"]).dt.tz_convert(None)

    if to_csv:
        if SIGNALS_PATH.exists():
            df_out.to_csv(SIGNALS_PATH, mode="a", header=False, index=False)
        else:
            df_out.to_csv(SIGNALS_PATH, mode="w", header=True, index=False)

    # Log a summary message
    try:
        pkg_logger.info("Logged %d signals to %s", len(df_out), SIGNALS_PATH)
    except Exception:
        # Ensure logging errors don't crash the pipeline
        pass


def log_trade(signals: pd.DataFrame, filename: Optional[str] = None) -> None:
    """Log trade signals to a CSV file (trade log) and via package logger.

    Args:
        signals: DataFrame of trade records to append.
        filename: Optional filename under `logs/` (defaults to `trade_log.csv`).
    """
    if signals is None or signals.empty:
        return
    fname = filename or TRADES_PATH.name
    path = LOGS_DIR / fname
    if path.exists():
        signals.to_csv(path, mode="a", header=False, index=False)
    else:
        signals.to_csv(path, mode="w", header=True, index=False)

    # Emit logs for each trade (concise)
    for _, row in signals.iterrows():
        try:
            pkg_logger.info("Trade logged: %s %s entry=%s stop=%s size=%s",
                            row.get("datetime", ""), row.get("signal", ""),
                            row.get("entry", ""), row.get("stop", ""), row.get("position_size", ""))
        except Exception:
            continue


def agent_log(message: str, /, *args) -> None:
    """Emit a plain-text, human-friendly progress message for interactive runs.

    This prints to stdout prefixed with 'AGENT:' and also logs at INFO level.
    Use for short, step-by-step messages the user can follow.
    """
    try:
        text = message % args if args else message
    except Exception:
        text = message
    # Plain console output for human readability
    try:
        print(f"AGENT: {text}")
    except Exception:
        pass
    # Also log via the package logger
    try:
        pkg_logger.info(text)
    except Exception:
        pass
