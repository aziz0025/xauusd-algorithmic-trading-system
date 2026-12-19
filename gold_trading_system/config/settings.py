"""Application configuration for the XAUUSD algorithmic trading system.

Configuration is a single flat dataclass (:class:`AppConfig`) so it can be
serialised to / loaded from one flat JSON object (see ``config.example.json``
at the project root) and overridden field-by-field from environment variables
prefixed with ``GTS_`` (for example ``GTS_RISK_PER_TRADE_EUR=3.5``).

Safety invariant: ``live_trading`` must stay ``False``.  This system is
demo-only until it has been statistically validated, so
:meth:`AppConfig.validate` raises :class:`ValueError` if live trading is
enabled.  There is deliberately no environment or JSON value that can bypass
that check, because :func:`load_config` always validates before returning.

Monetary risk limits are expressed in the account currency (EUR by default).
Distances such as ``max_spread_points`` are expressed in broker *points*
(one point = ``SymbolSpecs.point`` in price terms, 0.01 for typical XAUUSD),
not pips and not price units; use :func:`points_to_price` to convert.
"""

from __future__ import annotations

import json
import os
from dataclasses import MISSING, asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Mapping
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

#: Timeframes accepted for ``timeframe_entry``.
VALID_TIMEFRAMES: tuple[str, ...] = (
    "M1", "M2", "M3", "M5", "M10", "M15", "M30", "H1", "H4", "D1", "W1", "MN1",
)

#: Prefix for environment-variable overrides, e.g. ``GTS_MAX_SPREAD_POINTS``.
ENV_PREFIX = "GTS_"


@dataclass
class AppConfig:
    """Flat application configuration with demo-safe defaults.

    All fields have defaults matching the initial broker setup
    (Vantage Markets, Standard STP, ``VantageMarkets-Demo``, EUR account,
    1:500 leverage) and the initial risk budget (EUR 2 risk per trade,
    EUR 20 max daily loss, EUR 30 max drawdown).
    """

    # --- Instrument / strategy -------------------------------------------
    symbol: str = "XAUUSD"
    symbol_candidates: list[str] = field(
        default_factory=lambda: ["XAUUSD", "XAUUSD.", "XAUUSDm", "GOLD"]
    )
    timeframe_entry: str = "M1"
    swing_strength: int = 2
    atr_period: int = 14
    cooldown_minutes: int = 15
    max_reversals_per_day: int = 3
    min_signal_quality: float = 0.6
    min_rr: float = 1.5
    trailing_stop_atr: float = 0.0  # 0 = trailing stop disabled
    partial_tp_r: float = 0.0  # 0 = partial take-profit disabled
    partial_tp_fraction: float = 0.5

    # --- Risk -------------------------------------------------------------
    risk_per_trade_eur: float = 2.0
    max_daily_loss_eur: float = 20.0
    max_drawdown_eur: float = 30.0
    max_open_positions: int = 1
    max_daily_trades: int = 10
    break_even_r: float = 1.0

    # --- Execution --------------------------------------------------------
    max_spread_points: int = 50
    entry_buffer_points: int = 10
    max_deviation_points: int = 20
    slippage_points: int = 5
    execution_delay_bars: int = 0
    commission_per_lot: float = 0.0
    swap_long_per_lot_night: float = 0.0
    swap_short_per_lot_night: float = 0.0
    conversion_rate: float = 1.0

    # --- Broker / account -------------------------------------------------
    live_trading: bool = False
    broker_name: str = "Vantage Markets"
    account_type: str = "Standard STP"
    server: str = "VantageMarkets-Demo"
    account_currency: str = "EUR"
    leverage: int = 500
    magic_number: int = 20261219

    # --- News filter ------------------------------------------------------
    news_pre_minutes: int = 30
    news_post_minutes: int = 30

    # --- Misc / paths -----------------------------------------------------
    timezone: str = "Europe/Berlin"
    data_dir: str = "data"
    reports_dir: str = "reports"
    state_dir: str = "state"
    log_dir: str = "logs"
    seed: int = 42

    # ------------------------------------------------------------------
    def validate(self) -> "AppConfig":
        """Validate the configuration, raising ``ValueError`` on any problem.

        Returns ``self`` so calls can be chained.  In particular,
        ``live_trading=True`` always raises: this build is demo-only.
        """
        if self.live_trading:
            raise ValueError(
                "live_trading=True is not permitted: this system is demo-only "
                "until statistically validated. Set live_trading to false."
            )
        if not str(self.symbol).strip():
            raise ValueError("symbol must be a non-empty string")
        if not self.symbol_candidates or not all(
            str(s).strip() for s in self.symbol_candidates
        ):
            raise ValueError("symbol_candidates must be a non-empty list of symbols")
        if self.timeframe_entry not in VALID_TIMEFRAMES:
            raise ValueError(
                f"timeframe_entry must be one of {VALID_TIMEFRAMES}, "
                f"got {self.timeframe_entry!r}"
            )
        positive = {
            "risk_per_trade_eur": self.risk_per_trade_eur,
            "max_daily_loss_eur": self.max_daily_loss_eur,
            "max_drawdown_eur": self.max_drawdown_eur,
            "max_spread_points": self.max_spread_points,
            "break_even_r": self.break_even_r,
            "min_rr": self.min_rr,
            "leverage": self.leverage,
            "magic_number": self.magic_number,
            "max_open_positions": self.max_open_positions,
            "max_daily_trades": self.max_daily_trades,
            "swing_strength": self.swing_strength,
            "atr_period": self.atr_period,
            "conversion_rate": self.conversion_rate,
        }
        for name, value in positive.items():
            if value is None or float(value) <= 0:
                raise ValueError(f"{name} must be positive, got {value!r}")
        non_negative = {
            "entry_buffer_points": self.entry_buffer_points,
            "max_deviation_points": self.max_deviation_points,
            "slippage_points": self.slippage_points,
            "execution_delay_bars": self.execution_delay_bars,
            "commission_per_lot": self.commission_per_lot,
            "cooldown_minutes": self.cooldown_minutes,
            "max_reversals_per_day": self.max_reversals_per_day,
            "news_pre_minutes": self.news_pre_minutes,
            "news_post_minutes": self.news_post_minutes,
            "trailing_stop_atr": self.trailing_stop_atr,
            "partial_tp_r": self.partial_tp_r,
        }
        for name, value in non_negative.items():
            if value is None or float(value) < 0:
                raise ValueError(f"{name} must be >= 0, got {value!r}")
        if not 0.0 <= float(self.min_signal_quality) <= 1.0:
            raise ValueError(
                f"min_signal_quality must be within [0, 1], got {self.min_signal_quality!r}"
            )
        if not 0.0 < float(self.partial_tp_fraction) <= 1.0:
            raise ValueError(
                f"partial_tp_fraction must be within (0, 1], got {self.partial_tp_fraction!r}"
            )
        if self.max_daily_loss_eur < self.risk_per_trade_eur:
            raise ValueError(
                "max_daily_loss_eur must be at least risk_per_trade_eur "
                f"({self.max_daily_loss_eur} < {self.risk_per_trade_eur})"
            )
        if self.max_drawdown_eur < self.max_daily_loss_eur:
            raise ValueError(
                "max_drawdown_eur must be at least max_daily_loss_eur "
                f"({self.max_drawdown_eur} < {self.max_daily_loss_eur})"
            )
        for name in ("broker_name", "account_type", "server", "account_currency",
                     "data_dir", "reports_dir", "state_dir", "log_dir"):
            if not str(getattr(self, name)).strip():
                raise ValueError(f"{name} must be a non-empty string")
        try:
            ZoneInfo(self.timezone)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise ValueError(f"unknown timezone: {self.timezone!r}") from exc
        return self

    def to_dict(self) -> dict[str, Any]:
        """Return the configuration as a flat JSON-serialisable dict."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "AppConfig":
        """Build a config from a flat dict, rejecting unknown keys.

        Unknown keys raise ``ValueError`` so typos in a JSON config file are
        caught instead of silently ignored.  The result is validated.
        """
        if not isinstance(data, Mapping):
            raise ValueError(f"config data must be a mapping, got {type(data).__name__}")
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError(f"unknown config key(s): {', '.join(unknown)}")
        values = {k: _coerce_value(k, v) for k, v in data.items()}
        return cls(**values).validate()


def _field_defaults() -> dict[str, Any]:
    """Default value per field name (used for env-var type coercion)."""
    defaults: dict[str, Any] = {}
    for f in fields(AppConfig):
        if f.default_factory is not MISSING:
            defaults[f.name] = f.default_factory()
        else:
            defaults[f.name] = f.default
    return defaults


def _coerce_value(name: str, value: Any) -> Any:
    """Coerce ``value`` to the type of the ``AppConfig`` field ``name``.

    Accepts native JSON types as well as strings (from environment
    variables): booleans accept true/false/1/0/yes/no/on/off, lists accept a
    comma-separated string or a JSON array string.
    """
    default = _field_defaults().get(name)
    if isinstance(default, bool):
        if isinstance(value, bool):
            return value
        text = str(value).strip().lower()
        if text in {"true", "1", "yes", "on"}:
            return True
        if text in {"false", "0", "no", "off", ""}:
            return False
        raise ValueError(f"{name}: cannot interpret {value!r} as a boolean")
    if isinstance(default, int):
        try:
            return int(float(value)) if isinstance(value, str) else int(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name}: cannot interpret {value!r} as an integer") from exc
    if isinstance(default, float):
        try:
            return float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name}: cannot interpret {value!r} as a number") from exc
    if isinstance(default, list):
        if isinstance(value, (list, tuple)):
            return [str(v) for v in value]
        text = str(value).strip()
        if text.startswith("["):
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{name}: invalid JSON list {value!r}") from exc
            return [str(v) for v in parsed]
        return [part.strip() for part in text.split(",") if part.strip()]
    return str(value)


def _default_config_candidates() -> list[Path]:
    """Places searched for ``config.json`` when no path is given."""
    return [
        Path.cwd() / "config.json",
        Path(__file__).resolve().parents[2] / "config.json",
    ]


def load_config(path: str | Path | None = None) -> AppConfig:
    """Load configuration from JSON (if present) plus ``GTS_*`` env overrides.

    Resolution order: dataclass defaults, then the JSON file, then
    environment variables named ``GTS_<FIELD_NAME_UPPERCASE>``
    (e.g. ``GTS_RISK_PER_TRADE_EUR``, ``GTS_LIVE_TRADING``).

    If ``path`` is given the file must exist.  If ``path`` is ``None``, a
    ``config.json`` in the current directory or the project root is used if
    it exists; otherwise pure defaults (plus env overrides) are returned.
    The result is always validated, so ``GTS_LIVE_TRADING=true`` raises.
    """
    data: dict[str, Any] = {}
    config_path: Path | None = None
    if path is not None:
        config_path = Path(path)
        if not config_path.is_file():
            raise FileNotFoundError(f"config file not found: {config_path}")
    else:
        for candidate in _default_config_candidates():
            if candidate.is_file():
                config_path = candidate
                break
    if config_path is not None:
        raw = json.loads(config_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"{config_path}: top-level JSON value must be an object")
        data.update(raw)

    known = {f.name for f in fields(AppConfig)}
    for key, value in os.environ.items():
        if not key.startswith(ENV_PREFIX):
            continue
        field_name = key[len(ENV_PREFIX):].lower()
        if field_name in known:
            data[field_name] = _coerce_value(field_name, value)

    return AppConfig.from_dict(data)


def points_to_price(points: float, point: float) -> float:
    """Convert a distance in broker points to price units.

    ``point`` is the symbol's point size (e.g. 0.01 for XAUUSD with two
    digits), so ``points_to_price(50, 0.01) == 0.5``.
    """
    if point <= 0:
        raise ValueError(f"point must be positive, got {point!r}")
    return float(points) * float(point)


def price_to_points(distance: float, point: float) -> float:
    """Convert a price distance to broker points (inverse of points_to_price)."""
    if point <= 0:
        raise ValueError(f"point must be positive, got {point!r}")
    return float(distance) / float(point)


__all__ = [
    "AppConfig",
    "ENV_PREFIX",
    "VALID_TIMEFRAMES",
    "load_config",
    "points_to_price",
    "price_to_points",
]
