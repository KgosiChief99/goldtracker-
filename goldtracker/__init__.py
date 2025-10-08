"""GoldTracker package initializer.

Sets a basic logging configuration for the package so CLI runs and tests
emit useful logs by default. Honor GOLDTRACKER_LOG_LEVEL if present.
"""

from __future__ import annotations

import logging
import os
from logging.handlers import RotatingFileHandler
from pathlib import Path

# Basic package-level logging configuration with file rotation
_LEVEL = os.getenv("GOLDTRACKER_LOG_LEVEL", "INFO").upper()
root = logging.getLogger("goldtracker")

# Ensure logs directory exists
LOGS_DIR = Path(__file__).resolve().parents[0] / "logs"
LOGS_DIR.mkdir(parents=True, exist_ok=True)

# Console handler (only add if root logger has no handlers)
if not logging.getLogger().handlers:
    ch = logging.StreamHandler()
    ch.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    logging.getLogger().addHandler(ch)

# Rotating file handler for persistent logs
logfile = LOGS_DIR / "goldtracker.log"
fh = RotatingFileHandler(str(logfile), maxBytes=5 * 1024 * 1024, backupCount=3, encoding="utf-8")
fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
root.addHandler(fh)

try:
    root.setLevel(getattr(logging, _LEVEL, logging.INFO))
except Exception:
    root.setLevel(logging.INFO)

# Expose a convenience logger for modules to import
logger = root
