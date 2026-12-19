"""Execution cost model: spread, slippage, commission and swap.

Price convention: candle/reference prices are *mid* prices.  A buy
transaction (BUY entry or SELL exit) fills at the ask
(``mid + spread/2``) plus adverse slippage; a sell transaction (SELL
entry or BUY exit) fills at the bid (``mid - spread/2``) minus adverse
slippage.  Slippage is always adverse -- this simulator never grants
price improvement.

If an ``rng`` (``random.Random``) is passed to :meth:`CostModel.fill_price`
the slippage for that fill is drawn uniformly from
``[0, slippage_points]``; without an rng the full ``slippage_points``
is applied (the conservative deterministic choice).  The backtest
engine always passes a seeded rng, so runs are reproducible.

Commission convention: ``commission_per_lot`` is the *round-turn* cost
per 1.0 lot, charged once per trade (pro-rata on partial closes is
handled by charging it in full at entry).  Swap values are signed
amounts *added* to P/L per lot per night (typically negative for a
long gold position); the caller adds :meth:`CostModel.swap` to gross
P/L.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Optional

try:
    from ..core import BUY, SELL
except ImportError:  # pragma: no cover - direct module execution
    from gold_trading_system.core import BUY, SELL


@dataclass
class CostModel:
    commission_per_lot: float = 0.0
    swap_long: float = 0.0   # signed amount added to P/L per lot per night
    swap_short: float = 0.0  # signed amount added to P/L per lot per night
    slippage_points: float = 0.0
    spread_points_default: float = 30.0
    point: float = 0.01
    seed: int = 42

    def slippage_price(self, rng: Optional[random.Random] = None) -> float:
        """Adverse slippage in price units for one fill."""
        points = float(self.slippage_points or 0.0)
        if points <= 0:
            return 0.0
        if rng is not None:
            points = rng.uniform(0.0, points)
        return points * float(self.point)

    def fill_price(
        self,
        direction: str,
        reference_price: float,
        spread_price: Optional[float] = None,
        is_entry: bool = True,
        rng: Optional[random.Random] = None,
    ) -> float:
        """Fill price for opening/closing a position.

        ``direction`` is the *position* direction (``BUY``/``SELL``);
        ``is_entry`` distinguishes opening from closing, so exits cross
        the spread in the opposite direction.  ``reference_price`` is a
        mid price; ``spread_price`` is the full spread in price units
        (defaults to ``spread_points_default * point``).
        """
        if direction not in (BUY, SELL):
            raise ValueError(f"direction must be BUY or SELL, got {direction!r}")
        spread = (
            float(self.spread_points_default) * float(self.point)
            if spread_price is None
            else float(spread_price)
        )
        half = max(spread, 0.0) / 2.0
        slip = self.slippage_price(rng)
        # Buying the instrument: BUY entry or SELL exit -> pay the ask.
        buying = (direction == BUY) == bool(is_entry)
        if buying:
            return float(reference_price) + half + slip
        return float(reference_price) - half - slip

    def commission(self, volume: float) -> float:
        """Round-turn commission cost (positive number) for ``volume`` lots."""
        return abs(float(self.commission_per_lot or 0.0)) * abs(float(volume))

    def swap(self, direction: str, volume: float, nights: int) -> float:
        """Signed swap amount added to P/L for holding over ``nights``."""
        per_lot = self.swap_long if direction == BUY else self.swap_short
        return float(per_lot or 0.0) * abs(float(volume)) * max(int(nights), 0)


def _as_utc(value: Any) -> Optional[datetime]:
    if value is None:
        return None
    try:
        import pandas as pd

        stamp = pd.to_datetime(value, utc=True, errors="coerce")
        if pd.isna(stamp):
            return None
        return stamp.to_pydatetime()
    except Exception:
        if isinstance(value, datetime):
            return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
        return None


def nights_between(entry_time: Any, exit_time: Any) -> int:
    """Number of UTC midnights crossed between entry and exit (>= 0).

    This is the count of overnight swap charges.  Note brokers often
    charge triple swap on one weekday; that refinement is intentionally
    not modelled -- one charge per midnight, documented here.
    """
    entry = _as_utc(entry_time)
    exit_ = _as_utc(exit_time)
    if entry is None or exit_ is None or exit_ <= entry:
        return 0
    return max((exit_.date() - entry.date()).days, 0)
