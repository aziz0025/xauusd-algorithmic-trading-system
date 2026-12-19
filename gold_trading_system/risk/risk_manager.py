"""Central pre-trade risk gate with persisted daily state.

State (``<state_dir>/state.json``): current UTC ``day``, ``daily_pnl``,
``peak_equity``, ``seen_fingerprints`` (duplicate-signal guard),
``trades_today``, ``reversals_today``.  The emergency latch lives in its
own file via :class:`EmergencyStop`.  Day rollover (UTC) resets the daily
counters and fingerprints but NEVER the emergency latch and never the
peak equity (drawdown is measured from the all-time peak).

``check_new_trade`` collects *all* blocking reasons (not just the first)
and returns ``(ok, reasons)`` where ``reasons`` is empty iff ``ok``.
Breaching the daily-loss or max-drawdown limit in ``record_trade_result``
latches the emergency stop — recovery then requires an explicit
``reset_emergency()`` by the operator, even on the next day.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..core import Signal, SymbolSpecs
from .emergency_stop import EmergencyStop

try:  # Config is built in parallel; only attributes are read.
    from ..config.settings import AppConfig, load_config  # noqa: F401
except Exception:  # pragma: no cover
    AppConfig = Any  # type: ignore
    load_config = None  # type: ignore

_MAX_DATA_AGE_SECONDS = 120.0


def _field(obj: Any, name: str, default: Any = None) -> Any:
    """Read ``name`` from an object attribute or a dict key."""
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


class RiskManager:
    def __init__(self, cfg: Any, state_dir: str | os.PathLike | None = None):
        self.cfg = cfg
        self.state_dir = Path(state_dir or getattr(cfg, "state_dir", "state"))
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.state_dir / "state.json"
        self.emergency = EmergencyStop(self.state_dir / "emergency_stop.json")
        self._state = self._load()
        self._rollover_if_needed()

    # -- persistence ---------------------------------------------------------
    def _default_state(self) -> dict:
        return {"day": self._today(), "daily_pnl": 0.0, "peak_equity": 0.0,
                "seen_fingerprints": [], "trades_today": 0,
                "reversals_today": 0}

    def _load(self) -> dict:
        try:
            state = json.loads(self.state_path.read_text(encoding="utf-8"))
            merged = self._default_state()
            merged.update({k: state[k] for k in merged if k in state})
            return merged
        except Exception:
            # Missing/corrupt state: start fresh but latch emergency if the
            # file existed and was corrupt — losing risk history is unsafe.
            if self.state_path.exists():
                self.emergency.trigger("risk state file corrupt/unreadable")
            return self._default_state()

    def _save(self) -> None:
        tmp = self.state_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self._state, indent=2), encoding="utf-8")
        os.replace(tmp, self.state_path)

    @staticmethod
    def _today(when: datetime | None = None) -> str:
        moment = when or datetime.now(timezone.utc)
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=timezone.utc)
        return moment.astimezone(timezone.utc).date().isoformat()

    def _rollover_if_needed(self, when: datetime | None = None) -> None:
        today = self._today(when)
        if self._state.get("day") != today:
            self._state.update({"day": today, "daily_pnl": 0.0,
                                "seen_fingerprints": [], "trades_today": 0,
                                "reversals_today": 0})
            # Deliberately NOT reset: peak_equity and the emergency latch.
            self._save()

    # -- pre-trade gate --------------------------------------------------------
    def check_new_trade(self, signal: Signal, account: Any,
                        specs: SymbolSpecs, spread_points: float | None,
                        open_positions_count: int,
                        data_age_seconds: float | None = None,
                        connected: bool = True,
                        news_blocked: bool = False) -> tuple[bool, list[str]]:
        """Return ``(True, [])`` if the trade may proceed, else
        ``(False, [every blocking reason])``."""
        self._rollover_if_needed()
        cfg = self.cfg
        reasons: list[str] = []

        if self.emergency.is_triggered():
            reasons.append(f"emergency stop latched: {self.emergency.reason}")
        if not connected:
            reasons.append("broker not connected")
        if news_blocked:
            reasons.append("news blackout window active")
        if data_age_seconds is not None and data_age_seconds > _MAX_DATA_AGE_SECONDS:
            reasons.append(f"stale market data: {data_age_seconds:.0f}s old "
                           f"(max {_MAX_DATA_AGE_SECONDS:.0f}s)")

        max_spread = float(getattr(cfg, "max_spread_points", 50.0))
        if spread_points is not None and spread_points > max_spread:
            reasons.append(f"spread {spread_points:.0f} points exceeds "
                           f"max {max_spread:.0f}")

        max_positions = int(getattr(cfg, "max_open_positions", 1))
        if open_positions_count >= max_positions:
            reasons.append(f"open positions {open_positions_count} >= "
                           f"max {max_positions}")
        max_trades = int(getattr(cfg, "max_daily_trades", 10))
        if self._state["trades_today"] >= max_trades:
            reasons.append(f"trades today {self._state['trades_today']} >= "
                           f"max {max_trades}")

        daily_pnl = float(self._state["daily_pnl"])
        max_daily_loss = float(getattr(cfg, "max_daily_loss_eur", 20.0))
        if daily_pnl <= -max_daily_loss:
            reasons.append(f"daily loss limit hit: PnL {daily_pnl:.2f} <= "
                           f"-{max_daily_loss:.2f}")

        equity = float(_field(account, "equity", 0.0) or 0.0)
        if equity > float(self._state["peak_equity"]):
            self._state["peak_equity"] = equity
            self._save()
        peak = float(self._state["peak_equity"])
        max_drawdown = float(getattr(cfg, "max_drawdown_eur", 30.0))
        if peak > 0 and equity > 0 and peak - equity >= max_drawdown:
            reasons.append(f"max drawdown hit: peak {peak:.2f} - equity "
                           f"{equity:.2f} = {peak - equity:.2f} >= "
                           f"{max_drawdown:.2f}")

        account_currency = _field(account, "currency", None)
        expected_currency = getattr(cfg, "account_currency", "EUR")
        if account_currency and expected_currency \
                and str(account_currency).upper() != str(expected_currency).upper() \
                and not getattr(cfg, "allow_currency_mismatch", False):
            reasons.append(f"account currency {account_currency} != configured "
                           f"{expected_currency} (risk limits are denominated "
                           f"in {expected_currency})")

        if signal is not None:
            if signal.fingerprint() in self._state["seen_fingerprints"]:
                reasons.append("duplicate signal fingerprint already traded")
            min_quality = float(getattr(cfg, "min_signal_quality", 0.6))
            if signal.quality < min_quality:
                reasons.append(f"signal quality {signal.quality:.2f} below "
                               f"min {min_quality:.2f}")
            min_rr = float(getattr(cfg, "min_rr", 1.5))
            if signal.rr < min_rr:
                reasons.append(f"signal RR {signal.rr:.2f} below min {min_rr:.2f}")
            if specs is not None and specs.stops_level_points > 0:
                distance_points = specs.price_to_points(signal.risk_distance)
                if distance_points < specs.stops_level_points:
                    reasons.append(f"stop distance {distance_points:.1f} points "
                                   f"inside broker stops level "
                                   f"{specs.stops_level_points}")

        return (len(reasons) == 0), reasons

    # -- bookkeeping ------------------------------------------------------------
    def register_signal(self, signal: Signal) -> bool:
        """Record a signal as traded: stores its fingerprint and increments
        ``trades_today``.  Idempotent per fingerprint — registering the same
        signal twice counts once.  Returns True if newly registered."""
        self._rollover_if_needed()
        fingerprint = signal.fingerprint()
        if fingerprint in self._state["seen_fingerprints"]:
            return False
        self._state["seen_fingerprints"].append(fingerprint)
        self._state["trades_today"] += 1
        self._save()
        return True

    def record_reversal(self) -> int:
        """Increment and return today's reversal counter."""
        self._rollover_if_needed()
        self._state["reversals_today"] += 1
        self._save()
        return int(self._state["reversals_today"])

    def record_trade_result(self, pnl: float, equity: float,
                            when: datetime | None = None) -> dict:
        """Book a closed trade's PnL and the resulting equity.

        Latches the emergency stop if the daily-loss or drawdown limit is
        breached.  Returns :meth:`status`.
        """
        self._rollover_if_needed(when)
        self._state["daily_pnl"] = float(self._state["daily_pnl"]) + float(pnl)
        if equity > float(self._state["peak_equity"]):
            self._state["peak_equity"] = float(equity)
        self._save()
        max_daily_loss = float(getattr(self.cfg, "max_daily_loss_eur", 20.0))
        if float(self._state["daily_pnl"]) <= -max_daily_loss:
            self.emergency.trigger(
                f"daily loss limit breached: PnL "
                f"{float(self._state['daily_pnl']):.2f} <= -{max_daily_loss:.2f}")
        peak = float(self._state["peak_equity"])
        max_drawdown = float(getattr(self.cfg, "max_drawdown_eur", 30.0))
        if peak > 0 and peak - float(equity) >= max_drawdown:
            self.emergency.trigger(
                f"max drawdown breached: peak {peak:.2f} - equity "
                f"{float(equity):.2f} >= {max_drawdown:.2f}")
        return self.status()

    def update_equity(self, equity: float) -> float:
        """Track peak equity (drawdown reference). Returns the peak."""
        self._rollover_if_needed()
        if equity > float(self._state["peak_equity"]):
            self._state["peak_equity"] = float(equity)
            self._save()
        return float(self._state["peak_equity"])

    def trigger_emergency(self, reason: str) -> None:
        self.emergency.trigger(reason)

    def reset_emergency(self) -> None:
        """Explicit operator reset of the emergency latch (never automatic)."""
        self.emergency.reset()

    def status(self) -> dict:
        self._rollover_if_needed()
        return {
            "day": self._state["day"],
            "daily_pnl": float(self._state["daily_pnl"]),
            "peak_equity": float(self._state["peak_equity"]),
            "trades_today": int(self._state["trades_today"]),
            "reversals_today": int(self._state["reversals_today"]),
            "seen_signals": len(self._state["seen_fingerprints"]),
            "emergency_triggered": self.emergency.is_triggered(),
            "emergency_reason": self.emergency.reason,
            "limits": {
                "max_daily_loss_eur": float(getattr(self.cfg, "max_daily_loss_eur", 20.0)),
                "max_drawdown_eur": float(getattr(self.cfg, "max_drawdown_eur", 30.0)),
                "max_daily_trades": int(getattr(self.cfg, "max_daily_trades", 10)),
                "max_open_positions": int(getattr(self.cfg, "max_open_positions", 1)),
                "max_spread_points": float(getattr(self.cfg, "max_spread_points", 50.0)),
            },
        }
