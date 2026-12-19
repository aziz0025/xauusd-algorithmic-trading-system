"""Structured logging: JSON lines to file, readable lines to console.

``setup_logging(log_dir)`` writes JSON-lines records to
``<log_dir>/gts.log`` (machine-readable, one object per line) and plain
human-readable lines to stderr.  Safe to call repeatedly: previously
installed handlers from this module are replaced, never duplicated.
"""
from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

LOGGER_NAME = "gold_trading_system"

# LogRecord attributes that are not user-supplied extras.
_STANDARD_ATTRS = {
    "name", "msg", "args", "levelname", "levelno", "pathname", "filename",
    "module", "exc_info", "exc_text", "stack_info", "lineno", "funcName",
    "created", "msecs", "relativeCreated", "thread", "threadName",
    "processName", "process", "message", "asctime", "taskName",
}


class JsonFormatter(logging.Formatter):
    """Format a LogRecord as a single JSON object (one line)."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(
                record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "module": record.module,
            "line": record.lineno,
        }
        for key, value in record.__dict__.items():
            if key not in _STANDARD_ATTRS and not key.startswith("_"):
                payload[key] = value
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str, ensure_ascii=False)


def _resolve_log_file(log_dir: str | Path | None) -> Path:
    if log_dir is None:
        return Path("logs") / "gts.log"
    path = Path(log_dir)
    if path.suffix == ".log":
        return path
    return path / "gts.log"


def setup_logging(log_dir: str | Path | None = None,
                  level: int | str = logging.INFO,
                  name: str = LOGGER_NAME) -> logging.Logger:
    """Configure and return the application logger.

    File handler: JSON lines at ``<log_dir>/gts.log``.
    Console handler: readable ``time LEVEL logger: message`` on stderr.
    """
    if isinstance(level, str):
        level = getattr(logging, level.upper(), logging.INFO)
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False

    for handler in list(logger.handlers):
        if getattr(handler, "_gts_handler", False):
            logger.removeHandler(handler)
            handler.close()

    log_file = _resolve_log_file(log_dir)
    try:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setLevel(level)
        file_handler.setFormatter(JsonFormatter())
        file_handler._gts_handler = True  # type: ignore[attr-defined]
        logger.addHandler(file_handler)
    except OSError:
        # Console logging must keep working even if the log dir is unwritable.
        logging.getLogger(__name__).warning(
            "could not open log file %s; console logging only", log_file)

    console = logging.StreamHandler(sys.stderr)
    console.setLevel(level)
    console.setFormatter(logging.Formatter(
        "%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"))
    console._gts_handler = True  # type: ignore[attr-defined]
    logger.addHandler(console)
    return logger


__all__ = ["JsonFormatter", "setup_logging", "LOGGER_NAME"]
