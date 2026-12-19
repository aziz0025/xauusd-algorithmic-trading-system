"""Persisted emergency-stop latch.

Once triggered, the latch stays triggered across process restarts and day
rollovers.  It NEVER auto-resumes: the only way back is an explicit
:meth:`EmergencyStop.reset` call by a human/operator action.  State is a
small JSON file written atomically (temp file + rename).  A corrupt or
unreadable state file is treated as *triggered* (fail-safe: when in doubt,
do not trade).
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path


class EmergencyStop:
    """JSON-persisted latch at ``state_path``.

    File format: ``{"triggered": bool, "reason": str,
    "triggered_at": ISO-8601 UTC or null}``.
    """

    def __init__(self, state_path: str | os.PathLike):
        self.state_path = Path(state_path)
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.state_path.exists():
            self._write({"triggered": False, "reason": "", "triggered_at": None})

    # -- persistence -------------------------------------------------------
    def _write(self, state: dict) -> None:
        tmp = self.state_path.with_suffix(self.state_path.suffix + ".tmp")
        tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
        os.replace(tmp, self.state_path)

    def _read(self) -> dict:
        try:
            state = json.loads(self.state_path.read_text(encoding="utf-8"))
            if not isinstance(state, dict) or "triggered" not in state:
                raise ValueError("malformed emergency-stop state")
            return state
        except FileNotFoundError:
            return {"triggered": False, "reason": "", "triggered_at": None}
        except Exception as exc:  # corrupt file -> fail safe, stay stopped
            return {"triggered": True,
                    "reason": f"emergency-stop state unreadable ({exc}); "
                              f"treating as triggered",
                    "triggered_at": None}

    # -- public API ----------------------------------------------------------
    def trigger(self, reason: str) -> bool:
        """Latch the stop.  The first trigger reason is kept (root cause);
        re-triggering while latched does not overwrite it.  Returns True."""
        state = self._read()
        if not state.get("triggered"):
            self._write({
                "triggered": True,
                "reason": str(reason),
                "triggered_at": datetime.now(timezone.utc).isoformat(),
            })
        return True

    def is_triggered(self) -> bool:
        """Re-read from disk every call, so a trigger from another process
        (e.g. a monitoring script) is honoured immediately."""
        return bool(self._read().get("triggered"))

    @property
    def reason(self) -> str:
        return str(self._read().get("reason", ""))

    @property
    def triggered_at(self) -> str | None:
        return self._read().get("triggered_at")

    def reset(self) -> None:
        """Explicit manual reset — the ONLY way to clear the latch."""
        self._write({"triggered": False, "reason": "", "triggered_at": None})
