"""Fixed-risk position sizing.

Math
----
* Risk budget: ``risk_money = min(cfg.risk_per_trade_eur, account_balance)``
  (account currency; never risk more than the account holds).
* Loss per 1.0 lot if the stop is hit:
  ``loss_per_lot = |entry - stop_loss| * specs.value_per_price_unit(
  conversion_rate)`` where ``value_per_price_unit`` is the account-currency
  P/L per lot for a 1.0 price move (tick_value/tick_size, converted).
* Raw volume ``risk_money / loss_per_lot`` is floored to ``volume_step``
  (rounding *down* so realised risk never exceeds the budget) and capped
  at ``volume_max``.
* REFUSAL: if the floored volume is below ``volume_min``, even the minimum
  lot risks more than the budget.  The trade is refused (``ok=False``,
  ``volume=0``) rather than silently over-risking; ``risk_amount`` then
  reports what the minimum lot *would* have risked.
* The stop distance must respect the broker ``stops_level_points``.
* Margin estimate: ``volume * contract_size * entry / leverage *
  conversion_rate``.  This is an approximation — it ignores broker margin
  currency, hedging/netting mode and margin tiers; the broker's own margin
  check at order time remains authoritative.  If the estimate exceeds the
  balance the trade is refused.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from ..core import SymbolSpecs

try:  # Config is built in parallel; only attributes are read.
    from ..config.settings import AppConfig, load_config  # noqa: F401
except Exception:  # pragma: no cover
    AppConfig = Any  # type: ignore
    load_config = None  # type: ignore


@dataclass
class SizingResult:
    ok: bool
    volume: float          # lots to trade (0.0 when refused)
    risk_amount: float     # account-currency loss if SL hit at `volume`
                           # (minimum-lot risk when refused for min lot)
    reason: str
    margin_estimate: float = 0.0


def _floor_to_step(volume: float, step: float) -> float:
    if step <= 0:
        return volume
    # Tiny epsilon guards float dust like 0.2999999999 for an exact 0.30.
    floored = math.floor(volume / step + 1e-9) * step
    return round(floored, 8)


def calculate_position_size(cfg: Any, specs: SymbolSpecs, entry: float,
                            stop_loss: float, account_balance: float,
                            conversion_rate: float = 1.0,
                            leverage: float = 500.0) -> SizingResult:
    """Size a trade so a stop-out loses at most the configured risk budget.

    ``conversion_rate`` converts the symbol's tick-value currency into the
    account currency (1.0 when MT5 already reports tick value in account
    currency).  See module docstring for the exact math and refusals.
    """
    distance = abs(float(entry) - float(stop_loss))
    if distance <= 0 or not math.isfinite(distance):
        return SizingResult(False, 0.0, 0.0,
                            "invalid stop distance (entry == stop_loss)")
    if account_balance <= 0:
        return SizingResult(False, 0.0, 0.0,
                            f"account balance {account_balance:.2f} is not positive")
    if conversion_rate <= 0 or leverage <= 0:
        return SizingResult(False, 0.0, 0.0,
                            "conversion_rate and leverage must be positive")

    distance_points = specs.price_to_points(distance)
    if specs.stops_level_points > 0 and distance_points < specs.stops_level_points:
        return SizingResult(
            False, 0.0, 0.0,
            f"stop distance {distance_points:.1f} points is inside broker "
            f"stops level {specs.stops_level_points} points")

    risk_budget = min(float(getattr(cfg, "risk_per_trade_eur", 2.0)),
                      float(account_balance))
    if risk_budget <= 0:
        return SizingResult(False, 0.0, 0.0, "risk budget is not positive")

    loss_per_lot = distance * specs.value_per_price_unit(conversion_rate)
    if loss_per_lot <= 0:
        return SizingResult(False, 0.0, 0.0,
                            "loss per lot is not positive (check symbol specs)")

    volume = _floor_to_step(risk_budget / loss_per_lot, specs.volume_step)
    if volume < specs.volume_min:
        min_lot_risk = specs.volume_min * loss_per_lot
        return SizingResult(
            False, 0.0, min_lot_risk,
            f"refused: minimum lot {specs.volume_min} risks "
            f"{min_lot_risk:.2f}, exceeding risk budget {risk_budget:.2f} "
            f"(stop distance {distance:.2f}); widen budget or skip trade")

    capped = volume > specs.volume_max
    if capped:
        volume = _floor_to_step(specs.volume_max, specs.volume_step)
    risk_amount = volume * loss_per_lot
    margin_estimate = (volume * specs.contract_size * float(entry)
                       / float(leverage) * conversion_rate)
    if margin_estimate > account_balance:
        return SizingResult(
            False, 0.0, risk_amount,
            f"refused: estimated margin {margin_estimate:.2f} exceeds "
            f"balance {account_balance:.2f}",
            margin_estimate=margin_estimate)

    reason = (f"volume {volume} risks {risk_amount:.2f} of budget "
              f"{risk_budget:.2f} (stop distance {distance:.2f}, "
              f"loss/lot {loss_per_lot:.2f})")
    if capped:
        reason += f"; capped at volume_max {specs.volume_max}"
    return SizingResult(True, volume, risk_amount, reason,
                        margin_estimate=margin_estimate)
