"""Lightweight CLI entrypoint for GoldTracker.

This module provides a thin wrapper so you can run the example pipeline with
python -m goldtracker.cli or import the CLI from scripts. It reuses the
argument parsing and run_example implementation from `goldtracker.main`.
"""

from __future__ import annotations

from goldtracker.main import _parse_args, run_example


def main() -> None:
    args = _parse_args()
    symbols = args.symbol or "GC=F"
    run_example(symbols=symbols,
                cash=args.cash,
                source=args.source,
                start=args.start,
                end=args.end,
                base_interval_override=args.base_interval,
                htf_interval_override=args.htf_interval)


if __name__ == "__main__":
    main()
