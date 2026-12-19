"""Order manager: risk gate -> position sizing -> duplicate check -> broker.

Normal blocks (risk limit, spread, sizing refusal, duplicate signal, broker
guard refusal) are returned as ``OrderResult(ok=False, comment=reason)`` —
never raised — so the demo runner loop can log and continue.  The broker
itself (paper by default, verified-demo MT5 only with ``execute_demo=True``)
remains the final safety authority.
"""
from __future__ import annotations

import logging
import math
from typing import Any

from ..core import OrderResult, Signal, SymbolSpecs

log = logging.getLogger(__name__)


def _interpret_gate(result: Any) -> tuple[bool, str]:
    """Normalise risk-gate results: (bool, reasons) / bool / dict / object."""
    if result is None:
        return True, ""
    if isinstance(result, bool):
        return result, "" if result else "blocked by risk manager"
    if isinstance(result, (tuple, list)):
        allowed = bool(result[0]) if result else True
        reasons = result[1] if len(result) > 1 else ""
        if isinstance(reasons, (list, tuple)):
            reason = "; ".join(str(r) for r in reasons)
        else:
            reason = str(reasons or "")
        return allowed, reason
    if isinstance(result, dict):
        allowed = result.get("allowed", result.get("ok", result.get("approved", True)))
        reasons = result.get("reasons", result.get("reason", result.get("comment", "")))
        if isinstance(reasons, (list, tuple)):
            reasons = "; ".join(str(r) for r in reasons)
        return bool(allowed), str(reasons or "")
    allowed = getattr(result, "allowed", getattr(result, "ok", True))
    reasons = getattr(result, "reasons", getattr(result, "reason", ""))
    if isinstance(reasons, (list, tuple)):
        reasons = "; ".join(str(r) for r in reasons)
    return bool(allowed), str(reasons or "")


class OrderManager:
    """Submit signals through risk checks and sizing to a broker."""

    def __init__(self, broker: Any, cfg: Any, risk_manager: Any = None,
                 specs: SymbolSpecs | None = None) -> None:
        self.broker = broker
        self.cfg = cfg
        self.risk_manager = risk_manager
        self.specs = specs

    # ------------------------------------------------------------------
    def _get_specs(self, signal: Signal) -> SymbolSpecs:
        if self.specs is not None:
            return self.specs
        try:
            self.specs = self.broker.symbol_specs(
                getattr(signal, "symbol", None) or getattr(self.cfg, "symbol", None))
        except TypeError:
            self.specs = self.broker.symbol_specs()
        except Exception:
            self.specs = SymbolSpecs(symbol=getattr(signal, "symbol", "XAUUSD") or "XAUUSD")
        return self.specs

    def _size_position(self, signal: Signal, specs: SymbolSpecs,
                       balance: float) -> tuple[float, str]:
        """Return (volume, reason); volume 0 means sizing refused."""
        try:
            from ..risk.position_sizing import calculate_position_size

            result = calculate_position_size(
                self.cfg, specs, float(signal.entry), float(signal.stop_loss),
                float(balance),
                conversion_rate=float(getattr(self.cfg, "conversion_rate", 1.0) or 1.0),
                leverage=float(getattr(self.cfg, "leverage", 500) or 500))
            if isinstance(result, (int, float)):
                return float(result), ""
            ok = getattr(result, "ok", None)
            volume = float(getattr(result, "volume", 0.0) or 0.0)
            reason = str(getattr(result, "reason", "") or "")
            if ok is False or volume <= 0:
                return 0.0, reason or "position sizing refused"
            return volume, reason
        except ImportError:
            pass  # fall through to the local fixed-risk calculation
        # Local fallback (same math): fixed EUR risk budget, floored to step,
        # refused rather than over-risked when even the minimum lot is too big.
        distance = abs(float(signal.entry) - float(signal.stop_loss))
        if distance <= 0:
            return 0.0, "invalid stop distance (entry == stop_loss)"
        risk_budget = min(float(getattr(self.cfg, "risk_per_trade_eur", 2.0) or 2.0),
                          float(balance))
        conversion = float(getattr(self.cfg, "conversion_rate", 1.0) or 1.0)
        loss_per_lot = distance * specs.value_per_price_unit(conversion)
        if risk_budget <= 0 or loss_per_lot <= 0:
            return 0.0, "risk budget / loss per lot is not positive"
        step = specs.volume_step or 0.01
        volume = round(math.floor((risk_budget / loss_per_lot) / step + 1e-9) * step, 8)
        volume = min(volume, specs.volume_max)
        if volume < specs.volume_min:
            return 0.0, (f"refused: minimum lot {specs.volume_min} risks "
                         f"{specs.volume_min * loss_per_lot:.2f}, exceeding risk "
                         f"budget {risk_budget:.2f}")
        return volume, f"volume {volume} risks {volume * loss_per_lot:.2f}"

    # ------------------------------------------------------------------
    def submit_signal(self, signal: Signal, spread_points: float | None = None,
                      execute_demo: bool = False,
                      news_blocked: bool = False,
                      data_age_seconds: float | None = None) -> OrderResult:
        """Run the full gate chain and submit to the broker if allowed."""
        if getattr(self.cfg, "live_trading", False):
            return OrderResult(
                ok=False,
                comment="REFUSED: live_trading=True (hard-disabled; demo/paper only)")
        specs = self._get_specs(signal)
        try:
            account = self.broker.account_info()
        except Exception as exc:
            return OrderResult(ok=False, comment=f"broker account unavailable: {exc}")
        try:
            open_positions = self.broker.positions()
        except Exception:
            open_positions = []

        # 1) Risk gate (spread, limits, duplicate fingerprint, quality, RR).
        if self.risk_manager is not None:
            try:
                gate = self.risk_manager.check_new_trade(
                    signal, account, specs, spread_points,
                    len(open_positions),
                    data_age_seconds=data_age_seconds,
                    connected=True, news_blocked=news_blocked)
            except TypeError:
                try:
                    gate = self.risk_manager.check_new_trade(signal, account, specs,
                                                             spread_points,
                                                             len(open_positions))
                except Exception as exc:
                    return OrderResult(ok=False, comment=f"risk check error: {exc}")
            except Exception as exc:
                return OrderResult(ok=False, comment=f"risk check error: {exc}")
            allowed, reason = _interpret_gate(gate)
            if not allowed:
                log.info("signal blocked by risk manager: %s", reason)
                return OrderResult(ok=False, comment=reason or "blocked by risk manager")
        else:
            max_spread = float(getattr(self.cfg, "max_spread_points", 50) or 50)
            if spread_points is not None and float(spread_points) > max_spread:
                return OrderResult(
                    ok=False,
                    comment=f"spread {spread_points:.0f} points exceeds max {max_spread:.0f}")
            if news_blocked:
                return OrderResult(ok=False, comment="news blackout window active")

        # 2) Fixed-risk position sizing (refuses rather than over-risking).
        balance = float(getattr(account, "balance", 0.0) or 0.0)
        volume, sizing_reason = self._size_position(signal, specs, balance)
        if volume <= 0:
            log.info("signal blocked by sizing: %s", sizing_reason)
            return OrderResult(ok=False, comment=sizing_reason or "position sizing refused")

        # 3) Duplicate prevention: register before sending so the same
        #    signal can never be submitted twice, even after a restart.
        if self.risk_manager is not None and hasattr(self.risk_manager, "register_signal"):
            try:
                newly = self.risk_manager.register_signal(signal)
            except Exception as exc:
                return OrderResult(ok=False, comment=f"signal registration error: {exc}")
            if newly is False:
                return OrderResult(
                    ok=False, volume=volume,
                    comment="duplicate signal fingerprint already traded")

        # 4) Broker (paper fill, or verified-demo MT5 order).
        try:
            result = self.broker.send_market_order(
                signal, volume, execute_demo=execute_demo)
        except TypeError:
            try:
                result = self.broker.send_market_order(signal, volume)
            except Exception as exc:
                return OrderResult(ok=False, volume=volume,
                                   comment=f"broker refused: {exc}")
        except Exception as exc:
            # Includes MT5 demo-guard refusals (real account, execute_demo
            # not set): a normal block here, reported not raised.
            log.warning("broker refused order: %s", exc)
            return OrderResult(ok=False, volume=volume,
                               comment=f"broker refused: {exc}")
        if isinstance(result, dict):
            result = OrderResult(
                ok=bool(result.get("ok", False)),
                retcode=int(result.get("retcode", 0) or 0),
                order=int(result.get("order", 0) or 0),
                deal=int(result.get("deal", 0) or 0),
                volume=float(result.get("volume", volume) or volume),
                price=float(result.get("price", 0.0) or 0.0),
                comment=str(result.get("comment", "") or ""),
                request=dict(result.get("request", {}) or {}))
        if not result.volume:
            result.volume = volume
        log.info("order submitted: ok=%s volume=%s price=%s comment=%s",
                 result.ok, result.volume, result.price, result.comment)
        return result


__all__ = ["OrderManager"]
