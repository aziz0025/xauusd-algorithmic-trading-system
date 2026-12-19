"""Stop-and-reverse decision logic (pure, no broker/state side effects).

Given an open position and a fresh opposite-direction signal, decide:

* ``'hold'``    — keep the position: no/weak opposite signal, position too
  young (< ``cfg.cooldown_minutes`` in trade), or still inside the cooldown
  after the last reversal.  Avoids churn on noise.
* ``'close'``   — exit but do NOT open the reverse: the opposite signal is
  strong, yet a daily limit (max reversals or max daily trades) forbids a
  new position.
* ``'reverse'`` — close and open in the opposite direction: strong signal
  (quality >= max(``cfg.min_signal_quality``, 0.7)) and every limit passes.

The caller executes the decision and persists counters; this module only
decides, which keeps it trivially unit-testable and backtestable.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from ..core import Signal

try:  # Config is built in parallel; only attributes are read.
    from ..config.settings import AppConfig, load_config  # noqa: F401
except Exception:  # pragma: no cover
    AppConfig = Any  # type: ignore
    load_config = None  # type: ignore

_MIN_REVERSAL_QUALITY = 0.7


@dataclass
class ReversalDecision:
    action: str  # 'hold' | 'close' | 'reverse'
    reasons: list[str] = field(default_factory=list)


def _as_aware(value: Any) -> datetime | None:
    """Coerce datetime / pandas Timestamp / ISO string to aware UTC."""
    if value is None:
        return None
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
    if hasattr(value, "to_pydatetime"):
        value = value.to_pydatetime()
    if not isinstance(value, datetime):
        return None
    return value.replace(tzinfo=timezone.utc) if value.tzinfo is None \
        else value.astimezone(timezone.utc)


class StopReverseEngine:
    def __init__(self, cfg: Any):
        self.cfg = cfg

    def decide(self, position_direction: str, position_open_time: Any,
               now: Any, opposite_signal: Signal | None,
               reversals_today: int, trades_today: int,
               last_reversal_time: Any = None) -> ReversalDecision:
        cfg = self.cfg
        cooldown = float(getattr(cfg, "cooldown_minutes", 15.0))
        max_reversals = int(getattr(cfg, "max_reversals_per_day", 3))
        max_trades = int(getattr(cfg, "max_daily_trades", 10))
        min_quality = max(float(getattr(cfg, "min_signal_quality", 0.6)),
                          _MIN_REVERSAL_QUALITY)

        if opposite_signal is None:
            return ReversalDecision("hold", ["no opposite signal"])
        if opposite_signal.direction == position_direction:
            return ReversalDecision(
                "hold", [f"signal direction {opposite_signal.direction} is "
                         f"not opposite to position {position_direction}"])
        if opposite_signal.quality < min_quality:
            return ReversalDecision(
                "hold", [f"opposite signal quality "
                         f"{opposite_signal.quality:.2f} below reversal "
                         f"threshold {min_quality:.2f}"])

        now_dt = _as_aware(now)
        open_dt = _as_aware(position_open_time)
        if now_dt is not None and open_dt is not None:
            minutes_in_trade = (now_dt - open_dt).total_seconds() / 60.0
            if minutes_in_trade < cooldown:
                return ReversalDecision(
                    "hold", [f"position only {minutes_in_trade:.1f} min old, "
                             f"minimum {cooldown:.0f} min before reversing"])
        last_dt = _as_aware(last_reversal_time)
        if now_dt is not None and last_dt is not None:
            since_reversal = (now_dt - last_dt).total_seconds() / 60.0
            if since_reversal < cooldown:
                return ReversalDecision(
                    "hold", [f"last reversal {since_reversal:.1f} min ago, "
                             f"cooldown is {cooldown:.0f} min"])

        # Signal is strong and timing allows action; daily limits decide
        # between a plain exit and a full reversal.
        if reversals_today >= max_reversals:
            return ReversalDecision(
                "close", [f"strong opposite signal (quality "
                          f"{opposite_signal.quality:.2f}) but reversals "
                          f"today {reversals_today} >= max {max_reversals}; "
                          f"close without reversing"])
        if trades_today >= max_trades:
            return ReversalDecision(
                "close", [f"strong opposite signal (quality "
                          f"{opposite_signal.quality:.2f}) but trades today "
                          f"{trades_today} >= max {max_trades}; "
                          f"close without reversing"])

        return ReversalDecision(
            "reverse",
            [f"opposite {opposite_signal.direction} signal quality "
             f"{opposite_signal.quality:.2f} >= {min_quality:.2f}",
             f"cooldown satisfied ({cooldown:.0f} min), reversals today "
             f"{reversals_today}/{max_reversals}, trades today "
             f"{trades_today}/{max_trades}"])
