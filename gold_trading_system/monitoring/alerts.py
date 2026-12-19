"""Local alerts: JSON-lines file + log record.  No external sends.

Alerts are deliberately local-only (``<log_dir>/alerts.log``).  This system
never emails, messages or webhooks anyone from the trading loop; an operator
who wants notifications can tail the JSONL file with their own tooling.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

log = logging.getLogger("gold_trading_system.alerts")

_LEVELS = {
    "DEBUG": logging.DEBUG, "INFO": logging.INFO, "WARNING": logging.WARNING,
    "WARN": logging.WARNING, "ERROR": logging.ERROR,
    "CRITICAL": logging.CRITICAL,
}


class AlertManager:
    """Append structured alerts to ``alerts.log`` and the application log."""

    def __init__(self, log_dir: str | Path | None = None) -> None:
        if log_dir is None:
            self.path = Path("logs") / "alerts.log"
        else:
            path = Path(log_dir)
            self.path = path if path.suffix == ".log" else path / "alerts.log"

    def alert(self, level: str | int, message: str,
              context: dict | None = None) -> dict:
        """Record one alert. Returns the record written (JSON-safe dict)."""
        if isinstance(level, int):
            level_name = logging.getLevelName(level)
            level_no = level
        else:
            level_name = str(level).upper()
            level_no = _LEVELS.get(level_name, logging.INFO)
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": level_name,
            "message": str(message),
            "context": context or {},
        }
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, default=str, ensure_ascii=False) + "\n")
        except OSError as exc:
            log.warning("could not write alert to %s: %s", self.path, exc)
        log.log(level_no, "ALERT %s: %s %s", level_name, message,
                context or "")
        return record

    # Convenience wrappers -------------------------------------------------
    def info(self, message: str, context: dict | None = None) -> dict:
        return self.alert("INFO", message, context)

    def warning(self, message: str, context: dict | None = None) -> dict:
        return self.alert("WARNING", message, context)

    def error(self, message: str, context: dict | None = None) -> dict:
        return self.alert("ERROR", message, context)

    def critical(self, message: str, context: dict | None = None) -> dict:
        return self.alert("CRITICAL", message, context)


__all__ = ["AlertManager"]
