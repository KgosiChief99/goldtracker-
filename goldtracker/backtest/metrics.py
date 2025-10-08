from __future__ import annotations

import math
from typing import Dict

import numpy as np
import pandas as pd


def compute_trade_metrics(trades: pd.DataFrame) -> Dict:
    if trades is None or trades.empty:
        return {
            "num_trades": 0,
            "win_rate": 0.0,
            "avg_r": 0.0,
            "expectancy_r": 0.0,
            "max_drawdown": 0.0,
            "sharpe": 0.0,
            "avg_duration_minutes": 0.0,
        }

    df = trades.copy()
    # Ensure required columns exist
    for col in ("pnl_r", "entry_time", "exit_time"):
        if col not in df.columns:
            if col == "pnl_r":
                df[col] = 0.0
            else:
                df[col] = pd.NaT

    num_trades = len(df)
    wins = (df["pnl_r"] > 0).sum()
    losses = (df["pnl_r"] <= 0).sum()
    win_rate = float(wins) / float(max(1, num_trades))
    avg_r = float(df["pnl_r"].mean()) if num_trades else 0.0
    expectancy_r = float(df["pnl_r"].mean()) if num_trades else 0.0

    # Equity curve from R multiples
    equity = df["pnl_r"].cumsum()
    peak = equity.cummax()
    drawdown = equity - peak
    max_drawdown = float(drawdown.min()) if not drawdown.empty else 0.0

    # Sharpe on R series (approx) assuming unit time between trades
    r_series = df["pnl_r"].astype(float)
    if r_series.std(ddof=0) > 0:
        sharpe = float(r_series.mean() / (r_series.std(ddof=0) + 1e-12) * math.sqrt(252))
    else:
        sharpe = 0.0

    # Durations
    with np.errstate(invalid="ignore"):
        durations = (pd.to_datetime(df["exit_time"]) - pd.to_datetime(df["entry_time"]))
        durations_minutes = durations.dt.total_seconds() / 60.0
        avg_duration_minutes = float(np.nanmean(durations_minutes)) if len(durations_minutes) else 0.0

    return {
        "num_trades": int(num_trades),
        "win_rate": float(win_rate),
        "avg_r": float(avg_r),
        "expectancy_r": float(expectancy_r),
        "max_drawdown": float(max_drawdown),
        "sharpe": float(sharpe),
        "avg_duration_minutes": float(avg_duration_minutes),
    }


