from __future__ import annotations

from typing import List, Dict

import pandas as pd


def simulate_trades_from_signals(signals: pd.DataFrame, *, fee_per_trade: float = 0.0, slippage: float = 0.0) -> pd.DataFrame:
    """Simple next-bar execution simulator with SL/TP.

    Assumptions:
    - Entry at next-bar open.
    - Stop/target checked within bar using H/L; if both hit, priority = stop first.
    - Position size assumed present in signals ("position_size").
    - Columns expected: datetime, signal (buy/sell), entry (signal price), stop, target, position_size.
    """
    if signals is None or signals.empty:
        return pd.DataFrame(columns=[
            "entry_time", "exit_time", "side", "entry_price", "exit_price",
            "size", "stop", "target", "pnl_abs", "pnl_r", "exit_reason"
        ])

    trades: List[Dict] = []
    sig = signals.reset_index(drop=True)

    # We will simulate with next-row as execution bar; so iterate to len-2
    for i in range(len(sig) - 1):
        row = sig.loc[i]
        side = str(row.get("signal", "")).lower()
        if side not in ("buy", "sell"):
            continue

        # Next bar as execution bar
        next_bar = sig.loc[i + 1]
        entry_time = pd.to_datetime(next_bar.get("datetime"))
        open_px = float(next_bar.get("open", row.get("entry", 0.0)))

        size = float(row.get("position_size", 0.0) or 0.0)
        stop = float(row.get("stop", 0.0) or 0.0)
        target = float(row.get("target", 0.0) or 0.0)

        # Apply slippage to entry
        if side == "buy":
            entry_price = open_px + slippage
        else:
            entry_price = open_px - slippage

        # Walk forward bar-by-bar until exit
        exit_price = entry_price
        exit_time = entry_time
        exit_reason = "close"

        for j in range(i + 1, len(sig)):
            bar = sig.loc[j]
            bar_time = pd.to_datetime(bar.get("datetime"))
            high = float(bar.get("high", entry_price))
            low = float(bar.get("low", entry_price))
            close = float(bar.get("close", entry_price))

            if side == "buy":
                # Stop priority
                if low <= stop:
                    exit_price = stop
                    exit_time = bar_time
                    exit_reason = "stop"
                    break
                if high >= target:
                    exit_price = target
                    exit_time = bar_time
                    exit_reason = "target"
                    break
            else:
                if high >= stop:
                    exit_price = stop
                    exit_time = bar_time
                    exit_reason = "stop"
                    break
                if low <= target:
                    exit_price = target
                    exit_time = bar_time
                    exit_reason = "target"
                    break

            # Otherwise continue; if last bar, close at close
            exit_price = close
            exit_time = bar_time
            exit_reason = "close"

        # Fees applied both sides (enter+exit)
        pnl_abs = 0.0
        if side == "buy":
            pnl_abs = (exit_price - entry_price) * size - 2 * fee_per_trade
            risk = max(1e-12, (entry_price - stop))
            pnl_r = (exit_price - entry_price) / risk
        else:
            pnl_abs = (entry_price - exit_price) * size - 2 * fee_per_trade
            risk = max(1e-12, (stop - entry_price))
            pnl_r = (entry_price - exit_price) / risk

        trades.append({
            "entry_time": entry_time,
            "exit_time": exit_time,
            "side": side,
            "entry_price": entry_price,
            "exit_price": exit_price,
            "size": size,
            "stop": stop,
            "target": target,
            "pnl_abs": float(pnl_abs),
            "pnl_r": float(pnl_r),
            "exit_reason": exit_reason,
        })

    return pd.DataFrame(trades)


