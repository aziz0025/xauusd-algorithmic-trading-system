"""Broker/account subset of the configuration, plus credential lookup.

Credentials are read **only** from environment variables
(``MT5_LOGIN``, ``MT5_PASSWORD``, ``MT5_SERVER``, ``MT5_PATH``) — typically
loaded from a local ``.env`` file on the trading PC that is never committed.
No credential has a default value anywhere in this codebase, and credentials
must never be logged or written to reports.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from .settings import AppConfig


@dataclass(frozen=True)
class BrokerConfig:
    """Immutable broker/account settings extracted from :class:`AppConfig`."""

    broker_name: str = "Vantage Markets"
    account_type: str = "Standard STP"
    server: str = "VantageMarkets-Demo"
    account_currency: str = "EUR"
    leverage: int = 500
    symbol: str = "XAUUSD"
    symbol_candidates: tuple[str, ...] = ("XAUUSD", "XAUUSD.", "XAUUSDm", "GOLD")
    magic_number: int = 20261219
    max_spread_points: int = 50
    max_deviation_points: int = 20
    live_trading: bool = False

    @classmethod
    def from_app(cls, cfg: AppConfig) -> "BrokerConfig":
        """Extract broker settings from a (validated) application config."""
        cfg.validate()
        return cls(
            broker_name=cfg.broker_name,
            account_type=cfg.account_type,
            server=cfg.server,
            account_currency=cfg.account_currency,
            leverage=cfg.leverage,
            symbol=cfg.symbol,
            symbol_candidates=tuple(cfg.symbol_candidates),
            magic_number=cfg.magic_number,
            max_spread_points=cfg.max_spread_points,
            max_deviation_points=cfg.max_deviation_points,
            live_trading=cfg.live_trading,
        )

    @property
    def is_demo_server(self) -> bool:
        """True when the configured server name looks like a demo server."""
        return "demo" in self.server.lower()

    def validate(self) -> "BrokerConfig":
        """Raise ``ValueError`` if the broker settings are unsafe/invalid."""
        if self.live_trading:
            raise ValueError("live_trading=True is not permitted (demo-only build)")
        if not self.is_demo_server:
            raise ValueError(
                f"server {self.server!r} does not look like a demo server; "
                "refusing to configure a non-demo account"
            )
        if self.leverage <= 0 or self.magic_number <= 0:
            raise ValueError("leverage and magic_number must be positive")
        if not self.symbol.strip() or not self.symbol_candidates:
            raise ValueError("symbol and symbol_candidates must be non-empty")
        return self


def credentials_from_env() -> dict[str, Any]:
    """Return MT5 credentials from the environment only.

    Returns a dict with keys ``login`` (``int`` or ``None``), ``password``
    (``str`` or ``None``), ``server`` (``str`` or ``None``) and ``path``
    (``str`` or ``None``, the path to the MetaTrader 5 terminal executable).
    Missing variables yield ``None``; there are no secret defaults.  Callers
    must check for ``None`` login/password before attempting to connect and
    must never log the returned dict.
    """
    raw_login = os.environ.get("MT5_LOGIN", "").strip()
    login: int | None = None
    if raw_login:
        try:
            login = int(raw_login)
        except ValueError as exc:
            raise ValueError("MT5_LOGIN must be an integer account number") from exc
    password = os.environ.get("MT5_PASSWORD") or None
    server = os.environ.get("MT5_SERVER", "").strip() or None
    path = os.environ.get("MT5_PATH", "").strip() or None
    return {"login": login, "password": password, "server": server, "path": path}


__all__ = ["BrokerConfig", "credentials_from_env"]
