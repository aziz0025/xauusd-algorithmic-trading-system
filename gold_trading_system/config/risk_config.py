"""Risk-management subset of :class:`~.settings.AppConfig`.

Risk code should depend on :class:`RiskConfig` rather than the whole
application config, so the limits it enforces are explicit and cannot be
mutated accidentally through unrelated settings.  Monetary values are in the
account currency (EUR by default).
"""

from __future__ import annotations

from dataclasses import dataclass

from .settings import AppConfig


@dataclass(frozen=True)
class RiskConfig:
    """Immutable risk limits extracted from :class:`AppConfig`."""

    risk_per_trade_eur: float = 2.0
    max_daily_loss_eur: float = 20.0
    max_drawdown_eur: float = 30.0
    max_open_positions: int = 1
    max_daily_trades: int = 10
    max_spread_points: int = 50
    max_deviation_points: int = 20
    break_even_r: float = 1.0
    min_rr: float = 1.5
    min_signal_quality: float = 0.6
    cooldown_minutes: int = 15
    max_reversals_per_day: int = 3
    account_currency: str = "EUR"

    @classmethod
    def from_app(cls, cfg: AppConfig) -> "RiskConfig":
        """Extract the risk limits from a (validated) application config."""
        cfg.validate()
        return cls(
            risk_per_trade_eur=cfg.risk_per_trade_eur,
            max_daily_loss_eur=cfg.max_daily_loss_eur,
            max_drawdown_eur=cfg.max_drawdown_eur,
            max_open_positions=cfg.max_open_positions,
            max_daily_trades=cfg.max_daily_trades,
            max_spread_points=cfg.max_spread_points,
            max_deviation_points=cfg.max_deviation_points,
            break_even_r=cfg.break_even_r,
            min_rr=cfg.min_rr,
            min_signal_quality=cfg.min_signal_quality,
            cooldown_minutes=cfg.cooldown_minutes,
            max_reversals_per_day=cfg.max_reversals_per_day,
            account_currency=cfg.account_currency,
        )

    def validate(self) -> "RiskConfig":
        """Check the limits are internally consistent; raise ``ValueError``."""
        if self.risk_per_trade_eur <= 0:
            raise ValueError("risk_per_trade_eur must be positive")
        if self.max_daily_loss_eur < self.risk_per_trade_eur:
            raise ValueError("max_daily_loss_eur must be >= risk_per_trade_eur")
        if self.max_drawdown_eur < self.max_daily_loss_eur:
            raise ValueError("max_drawdown_eur must be >= max_daily_loss_eur")
        if self.max_open_positions < 1 or self.max_daily_trades < 1:
            raise ValueError("max_open_positions and max_daily_trades must be >= 1")
        if self.max_spread_points <= 0 or self.max_deviation_points < 0:
            raise ValueError("spread/deviation limits must be positive / non-negative")
        if self.break_even_r <= 0 or self.min_rr <= 0:
            raise ValueError("break_even_r and min_rr must be positive")
        if not 0.0 <= self.min_signal_quality <= 1.0:
            raise ValueError("min_signal_quality must be within [0, 1]")
        if self.cooldown_minutes < 0 or self.max_reversals_per_day < 0:
            raise ValueError("cooldown_minutes and max_reversals_per_day must be >= 0")
        return self


__all__ = ["RiskConfig"]
