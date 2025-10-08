"""goldtracker.main

Minimal orchestration for GoldTracker demonstrating a tiny end-to-end
pipeline using yfinance for historical data, a simple SMA crossover
signal, ATR-based stops, and CSV logging.

This file is intentionally small and depends on the utility modules in
``goldtracker/utils/``. Run as a module from the repository root:

```powershell
python -m goldtracker.main
```
"""

from __future__ import annotations

from pathlib import Path
import argparse
from typing import List
import sys
import re

# When running this file directly (python goldtracker/main.py) the package
# imports like `from goldtracker.utils import ...` can fail because the
# repository root isn't on sys.path. Ensure the parent directory of this
# package is on sys.path so imports resolve the same as when using
# `python -m goldtracker.main` from the repo root.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from goldtracker.utils import data_fetch, feature_engine, signal_generator, risk_manager
from goldtracker.utils import logger as log_utils
from goldtracker import config, logger


def run_example(symbols: List[str] | str = "GC=F", cash: float = 10_000.0, *,
                source: str | None = None, start: str | None = None, end: str | None = None,
                base_interval_override: str | None = None, htf_interval_override: str | None = None) -> None:
    """Run a tiny pipeline for the provided symbol(s) and log any generated signals.

    Uses yfinance (historical) by default. Writes signals to `goldtracker/logs/signals.csv`.
    """
    if isinstance(symbols, str):
        symbols = [symbols]

    all_signals = []
    params = config.DEFAULTS
    # If caller didn't pass source/start/end, prompt the user interactively
    prompt_source = None
    prompt_start = None
    prompt_end = None

    # Handle interactive source/start/end picks; be forgiving if the user
    # accidentally types a date into the source prompt by detecting date-like input.
    if source is None:
        raw = input(f"Source - 'yfinance' or 'mt5' (default {params['data']['source']}): ").strip()
        if not raw:
            prompt_source = params['data']['source']
        elif raw.lower() in ("yfinance", "mt5"):
            prompt_source = raw.lower()
        else:
            # If the user entered a date-looking string in the source prompt,
            # assume they intended to enter the start date and fall back to default source.
            if re.match(r"^\d{4}-\d{2}-\d{2}$", raw):
                logger.info("Detected date-like input in source prompt; treating '%s' as start date and using default source '%s'", raw, params['data']['source'])
                prompt_source = params['data']['source']
                prompt_start = raw
            else:
                logger.warning("Unrecognized source '%s'; using default '%s'", raw, params['data']['source'])
                prompt_source = params['data']['source']
    else:
        prompt_source = source

    # If we already detected a start date from the source prompt, skip asking
    if prompt_start is None:
        if start is None and source is None:
            raw_start = input("Start date (YYYY-MM-DD) or leave empty for default: ").strip()
            prompt_start = raw_start or None
        else:
            prompt_start = start

    if prompt_end is None:
        if end is None and source is None:
            raw_end = input("End date (YYYY-MM-DD) or leave empty for default: ").strip()
            prompt_end = raw_end or None
        else:
            prompt_end = end

    # Enforce trading base timeframe = 1h and HTF = 4h unless explicitly overridden
    def _validate_interval(value: str, allowed_hours: tuple[str, ...], default: str) -> str:
        """Validate and normalize an interval string.

        - Accepts simple formats like '30m', '60m', '1h', '4h', '1d'.
        - Normalizes common aliases '60m' -> '1h', '240m' -> '4h'.
        - If invalid, returns the provided default and prints a warning.
        """
        if not value:
            return default
        v = value.strip().lower()
        # Normalize minute aliases
        if v in ("60m", "60min"):
            v = "1h"
        if v in ("240m", "240min"):
            v = "4h"
        # Basic format check
        if v.endswith('m') or v.endswith('min') or v.endswith('h') or v.endswith('d'):
            # If allowed_hours supplied, check membership
            if allowed_hours and v not in allowed_hours:
                print(f"Warning: interval '{value}' not allowed; using default '{default}'.")
                return default
            return v
        print(f"Warning: interval '{value}' not understood; using default '{default}'.")
        return default
    # Allowed base intervals for safety (only allow hourly/minute/day patterns here)
    allowed_base = ('1h', '30m', '15m', '60m', '60min')
    if base_interval_override is not None:
        base_interval = _validate_interval(base_interval_override, allowed_base, '1h')
    else:
        base_interval = _validate_interval(params['data'].get('interval', '1h') or '1h', allowed_base, '1h')

    allowed_htf = ('4h', '240m', '240min')
    if htf_interval_override is not None:
        htf_interval = _validate_interval(htf_interval_override, allowed_htf, '4h')
    else:
        htf_interval = _validate_interval(params['data'].get('htf_interval', '4h') or '4h', allowed_htf, '4h')

    for symbol in symbols:
        logger.info("Starting pipeline for %s (source=%s, base=%s, htf=%s)", symbol, prompt_source, base_interval, htf_interval)
        log_utils.agent_log("Starting pipeline for %s (source=%s, base=%s, htf=%s)", symbol, prompt_source, base_interval, htf_interval)
        log_utils.agent_log("Fetching data for %s...", symbol)
        # Attempt to fetch from chosen source; if MT5 is unavailable, fallback to yfinance
        try:
            df = data_fetch.fetch_data(symbol,
                                     source=prompt_source,
                                     interval=base_interval,
                                     limit=params["data"]["limit"],
                                     start=prompt_start,
                                     end=prompt_end)
        except Exception as e:
            logger.warning("Primary source %s failed: %s", prompt_source, e)
            if prompt_source.lower() in ("mt5", "metatrader5"):
                fallback = params["data"]["source"] if params["data"]["source"] != "mt5" else "yfinance"
                logger.info("Falling back to %s...", fallback)
                log_utils.agent_log("Falling back to %s...", fallback)
                df = data_fetch.fetch_data(symbol, source=fallback, interval=params["data"]["interval"], limit=params["data"]["limit"], start=prompt_start, end=prompt_end)
            else:
                raise
        if df.empty:
            logger.info("No data for %s, skipping.", symbol)
            log_utils.agent_log("No data for %s, skipping.", symbol)
            continue

        # Compute features on base timeframe
        logger.info("Computing features on base timeframe for %s...", symbol)
        log_utils.agent_log("Computing features on base timeframe for %s...", symbol)
        df = feature_engine.compute_features(df, params=params)

        # Optionally fetch higher timeframe (HTF) and compute features for confirmation
        htf_df = None
        if params.get("confirmation", {}).get("use_htf", False):
            logger.info("Fetching HTF (%s) data for confirmation...", htf_interval)
            log_utils.agent_log("Fetching HTF (%s) data for confirmation...", htf_interval)
            # Use the same source as the base timeframe unless the caller explicitly chose otherwise
            htf_source = prompt_source or params["data"]["source"]
            htf_df = data_fetch.fetch_data(symbol, source=htf_source, interval=htf_interval, limit=200, start=prompt_start, end=prompt_end)
            if not htf_df.empty:
                htf_df = feature_engine.compute_features(htf_df, params=params)

        logger.info("Generating signals for %s...", symbol)
        log_utils.agent_log("Generating signals for %s...", symbol)
        signals = signal_generator.generate_signals(df, params=params, htf_df=htf_df)
        if signals.empty:
            logger.info("No signals generated for %s.", symbol)
            log_utils.agent_log("No signals generated for %s.", symbol)
            continue

        # Size positions and add metadata
        sizes = []
        for _, row in signals.iterrows():
            size = risk_manager.size_position(cash, row["entry"], row["stop"], risk_pct=0.01)
            sizes.append(size)
        signals["position_size"] = sizes

        all_signals.append(signals)
        log_utils.log_signals(signals)
        logger.info("Signals for %s processed and logged (count=%d)", symbol, len(signals))
        log_utils.agent_log("Signals for %s processed and logged (count=%d)", symbol, len(signals))

    if all_signals:
        print("Signals logged to goldtracker/logs/signals.csv")
    else:
        print("No signals generated.")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run GoldTracker example pipeline")
    p.add_argument("-s", "--symbol", help="Symbol to fetch (can be repeated)", action="append")
    p.add_argument("--source", choices=["yfinance", "mt5"], help="Data source to use")
    p.add_argument("--start", help="Start date YYYY-MM-DD")
    p.add_argument("--end", help="End date YYYY-MM-DD")
    p.add_argument("--base-interval", help="Base timeframe interval (e.g. 1h). Default enforced to 1h unless explicitly provided.")
    p.add_argument("--htf-interval", help="Higher timeframe interval for confirmation (e.g. 4h). Default enforced to 4h unless explicitly provided.")
    p.add_argument("--cash", type=float, default=10000.0, help="Starting cash for sizing calculations")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    symbols = args.symbol or "GC=F"
    # If symbol was provided as a single string (not a list), argparse returns list via append; keep compatibility
    run_example(symbols=symbols,
                cash=args.cash,
                source=args.source,
                start=args.start,
                end=args.end,
                base_interval_override=args.base_interval,
                htf_interval_override=args.htf_interval)
    


