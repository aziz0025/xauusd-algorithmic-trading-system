"""Open-position management: break-even, trailing stop, partial close.

Pure helpers first (unit-testable math), then :class:`TradeManager` which
applies them through a duck-typed broker:

* ``broker.modify_position(ticket, stop_loss=<price>, take_profit=<price>)``
* ``broker.close_position(ticket, volume=<lots>)``  (omit volume = full)

Broker calls may return ``None``, a bool, or an object/dict with ``ok``;
exceptions and explicit failures are logged and reported in the returned
action list instead of crashing the management loop.  A stop is only ever
moved in the position's favour.
"""
from __future__ import annotations

import logging
import math
from typing import Any

from ..core import BUY, SELL, SymbolSpecs, sign

try:  # Config is built in parallel; only attributes are read.
    from ..config.settings import AppConfig, load_config  # noqa: F401
except Exception:  # pragma: no cover
    AppConfig = Any  # type: ignore
    load_config = None  # type: ignore

logger = logging.getLogger(__name__)


def _field(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def break_even_price(position: Any, specs: SymbolSpecs,
                     costs_points: float = 0.0) -> float:
    """Stop price that exits at (approximately) zero PnL.

    ``price_open + sign * costs_points * specs.point`` where ``costs_points``
    covers spread/commission/swap expressed in points, so a BUY stop sits
    slightly above entry and a SELL stop slightly below it.
    """
    direction = _field(position, "direction", BUY)
    price_open = float(_field(position, "price_open", 0.0))
    return price_open + sign(direction) * float(costs_points) * specs.point


def should_activate_break_even(position: Any, current_price: float,
                               initial_risk_distance: float,
                               r_multiple: float = 1.0) -> bool:
    """True once unrealised profit reaches ``r_multiple`` x initial risk:
    ``sign * (current_price - price_open) >= r_multiple * risk_distance``."""
    if initial_risk_distance <= 0:
        return False
    direction = _field(position, "direction", BUY)
    price_open = float(_field(position, "price_open", 0.0))
    profit_distance = sign(direction) * (float(current_price) - price_open)
    return profit_distance >= float(r_multiple) * float(initial_risk_distance)


def trailing_stop_price(position: Any, current_price: float,
                        atr_value: float, multiplier: float) -> float | None:
    """ATR trailing stop candidate, or ``None`` if it would not improve.

    Candidate = ``current_price - sign * multiplier * atr_value``.  It is
    returned only if it strictly improves on the existing stop (higher for
    BUY, lower for SELL); a position with no stop (``stop_loss == 0``)
    accepts any candidate on the protective side of the current price.
    The stop therefore never moves against the position.
    """
    if atr_value is None or atr_value <= 0 or multiplier <= 0:
        return None
    direction = _field(position, "direction", BUY)
    s = sign(direction)
    candidate = float(current_price) - s * float(multiplier) * float(atr_value)
    current_stop = float(_field(position, "stop_loss", 0.0) or 0.0)
    if current_stop == 0.0:
        return candidate
    if s > 0 and candidate > current_stop:
        return candidate
    if s < 0 and candidate < current_stop:
        return candidate
    return None


def partial_close_volume(volume: float, fraction: float, step: float,
                         min_volume: float) -> float:
    """Lots to close for a partial exit, floored to the volume step.

    Returns 0.0 (do not partially close) if the floored amount is below
    ``min_volume``, or if it would leave a non-zero remainder below
    ``min_volume`` that the broker would reject.  ``fraction`` is clamped
    to [0, 1]; closing everything (fraction=1) returns the full volume.
    """
    if volume <= 0 or fraction <= 0:
        return 0.0
    fraction = min(1.0, float(fraction))
    raw = float(volume) * fraction
    if step > 0:
        raw = math.floor(raw / step + 1e-9) * step
    result = round(raw, 8)
    if result < min_volume:
        return 0.0
    remainder = round(float(volume) - result, 8)
    if 0 < remainder < min_volume:
        # Shrink by one step so the remainder becomes tradeable, if possible.
        result = round(result - step, 8) if step > 0 else 0.0
        remainder = round(float(volume) - result, 8)
        if result < min_volume or (0 < remainder < min_volume):
            return 0.0
    return result


def _call_ok(result: Any) -> bool:
    if result is None:
        return True
    if isinstance(result, bool):
        return result
    ok = _field(result, "ok", None)
    return True if ok is None else bool(ok)


class TradeManager:
    """Applies break-even / partial-close / trailing rules to a position.

    Config attributes read (with defaults): ``break_even_r`` (1.0),
    ``partial_tp_r`` / ``partial_tp_fraction`` (partial close at that R
    multiple; ``partial_tp_r=0`` disables), ``trailing_stop_atr`` (ATR
    multiplier, 0.0 = disabled), ``break_even_costs_points`` (0.0).
    Legacy aliases ``partial_close_fraction`` / ``trailing_atr_multiplier``
    are also honoured.  Partial close fires at most once per ticket per
    manager instance.
    """

    def __init__(self, broker: Any, cfg: Any, specs: SymbolSpecs):
        self.broker = broker
        self.cfg = cfg
        self.specs = specs
        self._partial_done: set[Any] = set()

    def manage(self, position: Any, current_price: float, atr_value: float,
               initial_risk_distance: float) -> list[str]:
        """Evaluate one position; return human-readable actions taken."""
        actions: list[str] = []
        ticket = _field(position, "ticket")
        direction = _field(position, "direction", BUY)
        s = sign(direction)
        current_stop = float(_field(position, "stop_loss", 0.0) or 0.0)
        break_even_r = float(getattr(self.cfg, "break_even_r", 1.0))
        reached_be = should_activate_break_even(
            position, current_price, initial_risk_distance, break_even_r)
        # Partial-close trigger: cfg.partial_tp_r (0 = disabled), or the
        # legacy partial_close_fraction firing at the break-even threshold.
        partial_r = float(getattr(self.cfg, "partial_tp_r", 0.0))
        if partial_r > 0:
            fraction = float(getattr(self.cfg, "partial_tp_fraction", 0.5))
        else:
            fraction = float(getattr(self.cfg, "partial_close_fraction", 0.0))
            partial_r = break_even_r if fraction > 0 else 0.0
        reached_partial = partial_r > 0 and fraction > 0 and \
            should_activate_break_even(position, current_price,
                                       initial_risk_distance, partial_r)
        if not reached_be and not reached_partial:
            return actions

        # 1) Break-even: move stop to entry (+costs) if that improves it.
        be_price = break_even_price(
            position, self.specs,
            float(getattr(self.cfg, "break_even_costs_points", 0.0)))
        be_improves = reached_be and (current_stop == 0.0 or \
            (s > 0 and be_price > current_stop) or \
            (s < 0 and be_price < current_stop))
        effective_stop = current_stop
        if be_improves:
            try:
                result = self.broker.modify_position(ticket, stop_loss=be_price)
                if _call_ok(result):
                    actions.append(f"break_even: ticket={ticket} sl={be_price:.2f}")
                    effective_stop = be_price
                    logger.info("break-even set ticket=%s sl=%.2f", ticket, be_price)
                else:
                    actions.append(f"break_even_failed: ticket={ticket} "
                                   f"broker rejected sl={be_price:.2f}")
                    logger.warning("break-even rejected ticket=%s", ticket)
            except Exception as exc:
                actions.append(f"break_even_failed: ticket={ticket} {exc}")
                logger.exception("break-even modify failed ticket=%s", ticket)

        # 2) Optional one-shot partial close at its R threshold.
        volume = float(_field(position, "volume", 0.0) or 0.0)
        if reached_partial and ticket not in self._partial_done and volume > 0:
            close_volume = partial_close_volume(
                volume, fraction, self.specs.volume_step, self.specs.volume_min)
            if close_volume > 0:
                try:
                    result = self.broker.close_position(ticket, volume=close_volume)
                    if _call_ok(result):
                        self._partial_done.add(ticket)
                        actions.append(f"partial_close: ticket={ticket} "
                                       f"volume={close_volume}")
                        logger.info("partial close ticket=%s volume=%s",
                                    ticket, close_volume)
                    else:
                        actions.append(f"partial_close_failed: ticket={ticket} "
                                       f"broker rejected volume={close_volume}")
                except Exception as exc:
                    actions.append(f"partial_close_failed: ticket={ticket} {exc}")
                    logger.exception("partial close failed ticket=%s", ticket)

        # 3) Optional ATR trailing, never worse than break-even/current stop.
        multiplier = float(getattr(self.cfg, "trailing_stop_atr",
                                   getattr(self.cfg, "trailing_atr_multiplier", 0.0)))
        if reached_be and multiplier > 0 and atr_value and atr_value > 0:
            probe = {"direction": direction, "stop_loss": effective_stop,
                     "price_open": _field(position, "price_open", 0.0)}
            candidate = trailing_stop_price(probe, current_price,
                                            atr_value, multiplier)
            # Trailing must also lock in at least break-even once reached.
            if candidate is not None and \
                    ((s > 0 and candidate >= be_price) or
                     (s < 0 and candidate <= be_price)):
                try:
                    result = self.broker.modify_position(
                        ticket, stop_loss=candidate)
                    if _call_ok(result):
                        actions.append(f"trailing_stop: ticket={ticket} "
                                       f"sl={candidate:.2f}")
                        logger.info("trailing stop ticket=%s sl=%.2f",
                                    ticket, candidate)
                    else:
                        actions.append(f"trailing_stop_failed: ticket={ticket} "
                                       f"broker rejected sl={candidate:.2f}")
                except Exception as exc:
                    actions.append(f"trailing_stop_failed: ticket={ticket} {exc}")
                    logger.exception("trailing modify failed ticket=%s", ticket)
        return actions
