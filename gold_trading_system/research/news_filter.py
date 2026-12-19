"""Economic-calendar news filter.

Gold reacts violently to high-impact USD releases (CPI, NFP, FOMC), so new
entries are blocked in a window around such events.  The calendar is loaded
from a user-supplied CSV with columns ``time,currency,event,impact``
(``time`` in UTC or with an explicit offset; ``impact`` one of
low/medium/high or 1/2/3).

When no calendar is loaded the filter is *unavailable*: it never blocks
trading, but :meth:`NewsFilter.status` says so explicitly so the absence of
news protection is visible in logs/reports instead of silently assumed.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import pandas as pd

IMPACT_RANKS: dict[str, int] = {
    "low": 1, "medium": 2, "med": 2, "high": 3,
    "1": 1, "2": 2, "3": 3,
}


def _impact_rank(value: Any) -> int:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return int(value)
    return IMPACT_RANKS.get(str(value).strip().lower(), 0)


class NewsFilter:
    """Blocks entries around high-impact economic events.

    Construct empty (``NewsFilter()``) for the unavailable state, or use
    :meth:`from_csv` / :meth:`from_dataframe` to load a calendar.
    """

    def __init__(self, events: pd.DataFrame | None = None) -> None:
        if events is None or len(events) == 0:
            self._events = pd.DataFrame(columns=["time", "currency", "event", "impact_rank"])
        else:
            frame = events.copy()
            frame.columns = [str(c).strip().lower() for c in frame.columns]
            missing = [c for c in ("time", "currency", "event", "impact")
                       if c not in frame.columns]
            if missing:
                raise ValueError(
                    f"news calendar is missing column(s) {missing}; "
                    "expected time,currency,event,impact"
                )
            self._events = pd.DataFrame(
                {
                    "time": pd.to_datetime(frame["time"], utc=True, errors="coerce",
                                           format="mixed"),
                    "currency": frame["currency"].astype(str).str.strip().str.upper(),
                    "event": frame["event"].astype(str),
                    "impact_rank": frame["impact"].map(_impact_rank).astype(int),
                }
            ).dropna(subset=["time"]).sort_values("time").reset_index(drop=True)

    @classmethod
    def from_csv(cls, path: str | Path) -> "NewsFilter":
        """Load a calendar CSV with columns ``time,currency,event,impact``."""
        file_path = Path(path)
        if not file_path.is_file():
            raise FileNotFoundError(f"news calendar file not found: {file_path}")
        separator = ";" if ";" in file_path.read_text(
            encoding="utf-8-sig", errors="replace"
        ).splitlines()[0] else ","
        return cls(pd.read_csv(file_path, sep=separator, encoding="utf-8-sig"))

    @classmethod
    def from_dataframe(cls, events: pd.DataFrame) -> "NewsFilter":
        """Build a filter from an in-memory calendar DataFrame."""
        return cls(events)

    @property
    def available(self) -> bool:
        """True when a non-empty calendar is loaded."""
        return len(self._events) > 0

    @property
    def event_count(self) -> int:
        """Number of calendar events loaded."""
        return int(len(self._events))

    def status(self) -> str:
        """Human-readable status for logs/reports."""
        if not self.available:
            return "unavailable: no calendar loaded"
        return f"active: {self.event_count} events"

    def is_blocked(
        self,
        ts: Any,
        pre_minutes: int = 30,
        post_minutes: int = 30,
        currencies: Iterable[str] = ("USD",),
        min_impact: str | int = "high",
    ) -> tuple[bool, str]:
        """Return ``(blocked, reason)`` for a prospective entry at ``ts``.

        Blocked when an event in one of ``currencies`` with impact at least
        ``min_impact`` falls inside ``[ts - post_minutes, ts + pre_minutes]``
        (equivalently, ``ts`` is within ``pre_minutes`` before to
        ``post_minutes`` after the event).  With no calendar loaded this
        returns ``(False, "unavailable: no calendar loaded")``.
        """
        if not self.available:
            return False, "unavailable: no calendar loaded"
        moment = pd.Timestamp(ts)
        if pd.isna(moment):
            return False, "invalid timestamp"
        if moment.tzinfo is None:
            moment = moment.tz_localize("UTC")
        moment = moment.tz_convert("UTC")
        wanted = {str(c).strip().upper() for c in currencies}
        min_rank = _impact_rank(min_impact)
        window_start = moment - pd.Timedelta(minutes=post_minutes)
        window_end = moment + pd.Timedelta(minutes=pre_minutes)
        events = self._events
        mask = (
            (events["time"] >= window_start)
            & (events["time"] <= window_end)
            & events["currency"].isin(wanted)
            & (events["impact_rank"] >= min_rank)
        )
        hits = events[mask]
        if hits.empty:
            return False, "no blocking news event"
        hit = hits.iloc[0]
        reason = (
            f"news block: {hit['currency']} {hit['event']} "
            f"at {hit['time'].isoformat()} "
            f"(-{pre_minutes}m/+{post_minutes}m window)"
        )
        return True, reason


__all__ = ["IMPACT_RANKS", "NewsFilter"]
