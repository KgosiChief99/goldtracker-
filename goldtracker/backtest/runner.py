from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from goldtracker.utils import data_fetch, feature_engine, signal_generator, risk_manager
from goldtracker.backtest.simulator import simulate_trades_from_signals
from goldtracker.backtest.metrics import compute_trade_metrics


@dataclass
class BacktestConfig:
    symbol: str
    start: Optional[str]
    end: Optional[str]
    cash: float = 10_000.0
    base_interval: str = "1h"
    htf_interval: str = "4h"
    use_htf: bool = True
    fee_per_trade: float = 0.0
    slippage: float = 0.0


def run_backtest(cfg: BacktestConfig, *, params: Optional[Dict] = None) -> Dict:
    # Enforce 1h/4h only
    if cfg.base_interval != "1h":
        raise ValueError("base_interval must be '1h'")
    if cfg.use_htf and cfg.htf_interval != "4h":
        raise ValueError("htf_interval must be '4h' when use_htf is True")

    run_id = str(uuid.uuid4())[:8]
    root = Path(__file__).resolve().parents[1]
    logs_dir = root / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    # Snapshot config
    (root / "configs" / "runs").mkdir(parents=True, exist_ok=True)
    (root / "data" / "features").mkdir(parents=True, exist_ok=True)
    cfg_path = root / "configs" / "runs" / f"{run_id}.json"
    cfg_path.write_text(json.dumps(asdict(cfg), indent=2))

    # Fetch base timeframe data
    df = data_fetch.fetch_data(cfg.symbol, source="yfinance", interval=cfg.base_interval, limit=2000, start=cfg.start, end=cfg.end)
    if df is None or df.empty:
        return {"run_id": run_id, "metrics": {"num_trades": 0}, "trades_path": None, "metrics_path": None}

    df = feature_engine.compute_features(df, params=params or {})

    htf_df = None
    if cfg.use_htf:
        htf_df = data_fetch.fetch_data(cfg.symbol, source="yfinance", interval=cfg.htf_interval, limit=1000, start=cfg.start, end=cfg.end)
        if htf_df is not None and not htf_df.empty:
            htf_df = feature_engine.compute_features(htf_df, params=params or {})

    # Generate signals (reusing existing logic)
    signals = signal_generator.generate_signals(df, params=params or {}, htf_df=htf_df)
    if signals is None or signals.empty:
        metrics = {"num_trades": 0}
        metrics_path = logs_dir / f"metrics_{run_id}.json"
        metrics_path.write_text(json.dumps(metrics, indent=2))
        return {"run_id": run_id, "metrics": metrics, "trades_path": None, "metrics_path": str(metrics_path)}

    # Position sizing reuse
    sizes = []
    for _, row in signals.iterrows():
        size = risk_manager.size_position(cfg.cash, row.get("entry"), row.get("stop"), risk_pct=0.01)
        sizes.append(size or 0.0)
    signals = signals.copy()
    signals["position_size"] = sizes

    # Merge in OHLC for simulation
    if not set(["open", "high", "low", "close"]).issubset(signals.columns):
        # Join from df on datetime
        ohlc = df[["datetime", "open", "high", "low", "close"]]
        signals = signals.merge(ohlc, on="datetime", how="left")

    # Simulate
    trades = simulate_trades_from_signals(signals, fee_per_trade=cfg.fee_per_trade, slippage=cfg.slippage)

    # Compute metrics
    metrics = compute_trade_metrics(trades)

    # Build features+labels for ML
    # Take indicator snapshot at signal time from df (1h base), joined by datetime
    feature_cols = [
        c for c in df.columns
        if c in (
            "open","high","low","close","volume",
            "sma_short","sma_long","sma_20","sma_50","sma_200",
            "ema_20","ema_50","atr","rsi_14","macd","macd_signal",
            "bb_mid","bb_upper","bb_lower",
        )
    ]
    signal_features = df[["datetime", *feature_cols]].copy()

    # Signals plus features
    sig_ext = signals.merge(signal_features, on="datetime", how="left")

    # Map simulated outcomes back to signal entries by nearest time >= entry_time
    # Here we align on entry timestamp == next-bar time used by simulator
    trades_map = trades[["entry_time","exit_time","pnl_r","exit_reason"]].copy()
    trades_map = trades_map.rename(columns={"entry_time":"signal_exec_time"})
    # Join on the execution time (next bar). If original signals datetime != exec time,
    # we keep both for downstream.
    sig_ext["signal_time"] = sig_ext["datetime"]
    # Attempt a left join on time equality; in more advanced setups use asof join
    sig_labels = sig_ext.merge(
        trades_map,
        left_on="signal_time",
        right_on="signal_exec_time",
        how="left",
    )

    # Labels
    sig_labels["label_success"] = (sig_labels["exit_reason"].fillna("") == "target").astype(int)
    # Duration in minutes
    sig_labels["label_duration_min"] = (
        pd.to_datetime(sig_labels["exit_time"]) - pd.to_datetime(sig_labels["signal_time"])
    ).dt.total_seconds() / 60.0
    sig_labels["label_pnl_r"] = sig_labels["pnl_r"].astype(float)

    # Persist features
    features_path = root / "data" / "features" / f"{run_id}.parquet"
    # Keep a compact set: identifiers, strategy fields, features, labels
    keep_cols = [
        "signal_time","signal","strategy","entry","stop","target","confidence","position_size",
        *feature_cols,
        "label_success","label_duration_min","label_pnl_r","exit_reason","exit_time",
    ]
    existing_cols = [c for c in keep_cols if c in sig_labels.columns]
    # Persist features (parquet preferred), fallback to CSV
    try:
        sig_labels[existing_cols].to_parquet(features_path, index=False)
    except Exception:
        features_path = root / "data" / "features" / f"{run_id}.csv"
        sig_labels[existing_cols].to_csv(features_path, index=False)

    # Persist artifacts
    trades_path = logs_dir / f"trades_{run_id}.parquet"
    metrics_path = logs_dir / f"metrics_{run_id}.json"
    # Persist trades to parquet or fallback to CSV if parquet engine unavailable
    try:
        trades.to_parquet(trades_path, index=False)
    except Exception:
        trades_path = logs_dir / f"trades_{run_id}.csv"
        trades.to_csv(trades_path, index=False)
    metrics_path.write_text(json.dumps(metrics, indent=2))

    return {
        "run_id": run_id,
        "metrics": metrics,
        "trades_path": str(trades_path),
        "metrics_path": str(metrics_path),
        "features_path": str(features_path),
    }


