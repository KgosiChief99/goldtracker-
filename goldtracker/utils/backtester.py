"""Walk-forward backtester for GoldTracker.

Minimal, well-integrated with existing modules:
- Uses `feature_engine.compute_features` to add indicators
- Uses `signal_generator.generate_signals` (or EnhancedSignalGenerator) to produce signals
- Uses `risk_manager.size_position` for legacy sizing or ComprehensiveRiskManager via apply_risk_management

Execution model:
- Next-open fills: signals generated at bar t are executed at open of t+1
- Slippage (pct) and fees (pct) applied to each trade

This file provides a Backtester class with a simple run_walkforward() API.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Dict, Any
import pandas as pd
import numpy as np
from pathlib import Path

from goldtracker.utils import feature_engine, signal_generator, risk_manager

@dataclass
class BacktestParams:
    train_window: int | pd.Timedelta = 24 * 30  # default bars (approx 30 days of hourly bars)
    test_window: int | pd.Timedelta = 24 * 7    # default bars (approx 7 days)
    step: int | pd.Timedelta = 24 * 7
    initial_cash: float = 10_000.0
    slippage_pct: float = 0.0005  # 5 bps
    fee_pct: float = 0.0
    execution: str = "next_open"  # only supported for now
    params: dict | None = None  # pass-through to feature_engine/signal_generator


class Backtester:
    def __init__(self, price_df: pd.DataFrame, strategy_callable: Callable = signal_generator.generate_signals, params: BacktestParams | None = None):
        """Create a Backtester.

        price_df: DataFrame with columns ['datetime','open','high','low','close','volume']
        strategy_callable: function(df, params=params, htf_df=None) -> DataFrame of signals
        params: BacktestParams
        """
        self.raw = price_df.copy()
        self._validate_input(self.raw)
        self.strategy_callable = strategy_callable
        self.params = params or BacktestParams()
        # canonicalize index
        self.raw = self.raw.sort_values("datetime").reset_index(drop=True)

    def _validate_input(self, df: pd.DataFrame) -> None:
        required = ['datetime', 'open', 'high', 'low', 'close']
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

    def _to_bar_index(self, idx: int) -> pd.Timestamp:
        return pd.Timestamp(self.raw.loc[idx, 'datetime'])

    def run_walkforward(self) -> Dict[str, Any]:
        """Run the walk-forward process and return results.

        Returns dict with keys: 'trades' (DataFrame), 'equity' (Series), 'summary' (dict)
        """
        df = self.raw.copy()
        n = len(df)
        train_w = int(self.params.train_window) if isinstance(self.params.train_window, int) else int(self.params.train_window)
        test_w = int(self.params.test_window) if isinstance(self.params.test_window, int) else int(self.params.test_window)
        step = int(self.params.step) if isinstance(self.params.step, int) else int(self.params.step)

        trades = []
        equity = []
        cash = float(self.params.initial_cash)
        nav = cash

        # We will iterate over start indices where train_end = i, test_start = i, test_end = i+test_w
        i = train_w
        while i + test_w <= n:
            train_slice = df.iloc[i - train_w:i].reset_index(drop=True)
            test_slice = df.iloc[i:i + test_w].reset_index(drop=True)

            # Compute features on train and test (test features computed using only test slice — safe for many rules)
            fe_train = feature_engine.compute_features(train_slice, params=self.params.params)
            fe_test = feature_engine.compute_features(test_slice, params=self.params.params)

            # Optional: allow strategy to learn from train slice (if it exposes a train API). For legacy generator, we just call it on test
            # Generate signals for the test slice. Signals must contain datetime, entry, stop, target, signal
            sigs = self.strategy_callable(fe_test, params=self.params.params, htf_df=None)
            if sigs is None or sigs.empty:
                i += step
                continue

            # Ensure signals are sorted by datetime and simulate
            sigs = sigs.sort_values('datetime').reset_index(drop=True)
            for _, s in sigs.iterrows():
                # We assume signal datetime corresponds to a row in fe_test; execute at next bar open if available
                try:
                    # find index in test_slice matching datetime
                    match_idx = fe_test[fe_test['datetime'] == s['datetime']].index
                    if len(match_idx) == 0:
                        continue
                    rel_idx = int(match_idx[0])
                    exec_idx = rel_idx + 1
                    if exec_idx >= len(test_slice):
                        # cannot execute within this test window; skip or execute at last bar open
                        continue
                    exec_price = float(test_slice.loc[exec_idx, 'open'])
                except Exception:
                    continue

                # Apply slippage and fees
                slippage = exec_price * float(self.params.slippage_pct)
                fee = exec_price * float(self.params.fee_pct)
                filled_price = exec_price + slippage if s['signal'] == 'buy' else exec_price - slippage

                # Determine size using legacy risk_manager.size_position (cash-based)
                size = risk_manager.size_position(cash, float(s['entry']), float(s['stop']), risk_pct=0.01) or 0.0

                # Compute realized pnl placeholder: we close at target or when opposite signal occurs; for minimal implementation
                # we close at target immediately in the test window if reachable (check if target crossed in subsequent bars)
                exit_price = None
                exit_idx = None
                for j in range(exec_idx, len(test_slice)):
                    high = float(test_slice.loc[j, 'high'])
                    low = float(test_slice.loc[j, 'low'])
                    if s['signal'] == 'buy':
                        if high >= float(s['target']):
                            exit_price = float(s['target'])
                            exit_idx = j
                            break
                        if low <= float(s['stop']):
                            exit_price = float(s['stop'])
                            exit_idx = j
                            break
                    else:
                        if low <= float(s['target']):
                            exit_price = float(s['target'])
                            exit_idx = j
                            break
                        if high >= float(s['stop']):
                            exit_price = float(s['stop'])
                            exit_idx = j
                            break

                # If not exited within test window, close at last close price
                if exit_price is None:
                    exit_price = float(test_slice.loc[len(test_slice) - 1, 'close'])
                    exit_idx = len(test_slice) - 1

                # Compute PnL
                if float(size) == 0:
                    pnl = 0.0
                else:
                    if s['signal'] == 'buy':
                        gross = (exit_price - filled_price) * float(size)
                    else:
                        gross = (filled_price - exit_price) * float(size)
                    total_fees = fee * float(size) * 2  # entry+exit
                    net = gross - total_fees
                    pnl = net

                trades.append({
                    'symbol': s.get('symbol', 'unknown'),
                    'entry_time': s['datetime'],
                    'entry_price': filled_price,
                    'exit_time': test_slice.loc[exit_idx, 'datetime'],
                    'exit_price': exit_price,
                    'size': float(size),
                    'pnl': float(pnl),
                    'strategy': s.get('strategy', 'unknown')
                })

                # update cash and nav
                cash += pnl
                nav = cash
                equity.append({'datetime': test_slice.loc[exit_idx, 'datetime'], 'nav': nav})

            i += step

        trades_df = pd.DataFrame(trades)
        equity_df = pd.DataFrame(equity).sort_values('datetime') if equity else pd.DataFrame([{'datetime': df.loc[0,'datetime'], 'nav': self.params.initial_cash}])

        summary = {
            'initial_cash': float(self.params.initial_cash),
            'final_cash': float(cash),
            'total_trades': len(trades_df),
            'net_pnl': float(cash - float(self.params.initial_cash))
        }

        return {'trades': trades_df, 'equity': equity_df, 'summary': summary}


__all__ = ['Backtester', 'BacktestParams']
