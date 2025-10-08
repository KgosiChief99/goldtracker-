from __future__ import annotations

import threading
from pathlib import Path
import sys
from typing import Any, Dict, Optional

import pandas as pd
from flask import Flask, render_template, request, jsonify, redirect, url_for

# Ensure repository root on sys.path when running directly
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Import the pipeline (works both as module and script)
from goldtracker.main import run_example
from goldtracker.backtest.runner import BacktestConfig, run_backtest


app = Flask(__name__, template_folder="templates")


STATE_LOCK = threading.Lock()
STATE: Dict[str, Any] = {
    "running": False,
    "last_run": None,  # dict of last run args
    "last_error": None,
    "bt_running": False,
    "bt_last": None,
}

ROOT = Path(__file__).resolve().parents[1]
LOGS_DIR = ROOT / "logs"
SIGNALS_PATH = LOGS_DIR / "signals.csv"


def _run_pipeline_background(args: Dict[str, Any]) -> None:
    try:
        run_example(
            symbols=args.get("symbols") or "GC=F",
            cash=float(args.get("cash") or 10000.0),
            source=args.get("source") or "yfinance",
            start=args.get("start"),
            end=args.get("end"),
            base_interval_override=args.get("base_interval") or "1h",
            htf_interval_override=args.get("htf_interval") or "4h",
        )
        with STATE_LOCK:
            STATE["last_error"] = None
    except Exception as e:
        with STATE_LOCK:
            STATE["last_error"] = str(e)
    finally:
        with STATE_LOCK:
            STATE["running"] = False


def _read_signals(limit: int = 100) -> pd.DataFrame:
    try:
        if not SIGNALS_PATH.exists():
            return pd.DataFrame()
        df = pd.read_csv(SIGNALS_PATH)
        return df.tail(limit)
    except Exception:
        return pd.DataFrame()


@app.get("/")
def index():
    df = _read_signals(limit=100)
    with STATE_LOCK:
        state = {
            "running": STATE["running"],
            "last_run": STATE["last_run"],
            "last_error": STATE["last_error"],
            "bt_running": STATE.get("bt_running"),
            "bt_last": STATE.get("bt_last"),
        }
    # Convert DataFrame preview for the template
    records = df.to_dict(orient="records") if not df.empty else []
    columns = list(df.columns) if not df.empty else []
    return render_template("index.html", state=state, columns=columns, records=records)


@app.after_request
def add_no_cache_headers(resp):
    resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    resp.headers["Pragma"] = "no-cache"
    resp.headers["Expires"] = "0"
    return resp


@app.post("/run")
def run_pipeline():
    with STATE_LOCK:
        if STATE["running"]:
            return redirect(url_for("index"))

    symbols = request.form.get("symbols", "GC=F")
    # Allow comma-separated list
    symbols_arg: Any = [s.strip() for s in symbols.split(",") if s.strip()] or ["GC=F"]
    args = {
        "symbols": symbols_arg,
        "cash": request.form.get("cash", "10000"),
        "source": request.form.get("source", "yfinance"),
        "start": request.form.get("start") or None,
        "end": request.form.get("end") or None,
        "base_interval": request.form.get("base_interval", "1h"),
        "htf_interval": request.form.get("htf_interval", "4h"),
    }

    with STATE_LOCK:
        STATE["running"] = True
        STATE["last_run"] = args
        STATE["last_error"] = None

    t = threading.Thread(target=_run_pipeline_background, args=(args,), daemon=True)
    t.start()
    return redirect(url_for("index"))


@app.post("/reset")
def reset_state():
    with STATE_LOCK:
        STATE["running"] = False
        STATE["last_run"] = None
        STATE["last_error"] = None
        STATE["bt_running"] = False
        STATE["bt_last"] = None
    return jsonify({"status": "reset"})


def _run_backtest_background(args: Dict[str, Any]) -> None:
    try:
        # Parse lenient/strict entries option from payload
        lenient_flag = str(args.get("lenient_entries", "")).lower() in ("1", "true", "on", "yes")
        strict_entries = not lenient_flag
        cfg = BacktestConfig(
            symbol=args.get("symbol") or "GC=F",
            start=args.get("start"),
            end=args.get("end"),
            cash=float(args.get("cash") or 10000.0),
            base_interval="1h",
            htf_interval="4h",
            use_htf=True,
            fee_per_trade=float(args.get("fee_per_trade") or 0.0),
            slippage=float(args.get("slippage") or 0.0),
        )
        params = {"strategies": {"strict_entries": strict_entries}}
        result = run_backtest(cfg, params=params)
        with STATE_LOCK:
            STATE["bt_last"] = result
            STATE["last_error"] = None
    except Exception as e:
        with STATE_LOCK:
            STATE["bt_last"] = None
            STATE["last_error"] = str(e)
    finally:
        with STATE_LOCK:
            STATE["bt_running"] = False


@app.post("/backtest")
def backtest():
    # Accept form or JSON
    payload = request.get_json(silent=True) or {}
    if not payload:
        payload = request.form.to_dict(flat=True)

    with STATE_LOCK:
        if STATE["bt_running"]:
            return jsonify({"status": "running", "result": STATE.get("bt_last")}), 202
        STATE["bt_running"] = True
        STATE["bt_last"] = None
        STATE["last_error"] = None

    t = threading.Thread(target=_run_backtest_background, args=(payload,), daemon=True)
    t.start()
    return jsonify({"status": "started"}), 202


@app.get("/backtest/status")
def backtest_status():
    with STATE_LOCK:
        return jsonify({
            "running": STATE.get("bt_running"),
            "result": STATE.get("bt_last"),
            "error": STATE.get("last_error"),
        })


@app.get("/status")
def status():
    with STATE_LOCK:
        return jsonify({
            "running": STATE["running"],
            "last_run": STATE["last_run"],
            "last_error": STATE["last_error"],
        })


@app.get("/signals")
def signals():
    limit = int(request.args.get("limit", 100))
    df = _read_signals(limit=limit)
    if df.empty:
        return jsonify({"columns": [], "records": []})
    return jsonify({
        "columns": list(df.columns),
        "records": df.to_dict(orient="records"),
    })


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)


