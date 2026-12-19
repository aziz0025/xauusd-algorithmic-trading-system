"""Previous-candle breakout strategy (closed candles only, no look-ahead).

Signal rule, evaluated on the LAST closed candle ``L`` against the candle
before it ``P``:

* BUY  iff ``close[L] > high[P] + buffer`` and ``close[L] > open[L]``
* SELL iff ``close[L] < low[P]  - buffer`` and ``close[L] < open[L]``

where ``buffer = buffer_points * specs.point``.  The breakout candle must
also pass body/range-vs-ATR filters, a spread filter, and a trend filter
(confirmed-swing market bias when non-zero, otherwise EMA50 slope).
Stop loss sits beyond the previous candle's opposite extreme (and at least
1 ATR from entry); take profit is ``rr`` times the risk distance.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import pandas as pd

from ..core import BUY, SELL, Signal, SymbolSpecs, sign
from .smc_strategy import market_bias

try:  # Config is built in parallel; fall back to the agreed defaults.
    from ..config.settings import AppConfig, load_config  # noqa: F401
except Exception:  # pragma: no cover - exercised only before config lands
    @dataclass
    class AppConfig:  # type: ignore[no-redef]
        risk_per_trade_eur: float = 2.0
        max_daily_loss_eur: float = 20.0
        max_drawdown_eur: float = 30.0
        max_spread_points: float = 50.0
        entry_buffer_points: float = 10.0
        break_even_r: float = 1.0
        min_signal_quality: float = 0.6
        min_rr: float = 1.5
        swing_strength: int = 2
        cooldown_minutes: float = 15.0
        max_reversals_per_day: int = 3
        max_daily_trades: int = 10
        max_open_positions: int = 1
        account_currency: str = "EUR"
        state_dir: str = "state"
        seed: int = 42

    def load_config(*args: Any, **kwargs: Any) -> AppConfig:  # type: ignore[no-redef]
        return AppConfig()


try:  # Research indicators are built in parallel.
    from ..research.market_analysis import atr as _research_atr
    from ..research.market_analysis import ema as _research_ema
except Exception:  # pragma: no cover
    _research_atr = None
    _research_ema = None


def _atr_last(df: pd.DataFrame, period: int = 14) -> float:
    """ATR at the last row. Wilder smoothing in the fallback implementation."""
    if _research_atr is not None:
        try:
            result = _research_atr(df, period)
            value = float(result.iloc[-1]) if hasattr(result, "iloc") \
                else float(result[-1]) if hasattr(result, "__len__") else float(result)
            if math.isfinite(value) and value > 0:
                return value
        except Exception:
            pass
    high, low, close = df["high"], df["low"], df["close"]
    prev_close = close.shift(1)
    true_range = pd.concat([high - low, (high - prev_close).abs(),
                            (low - prev_close).abs()], axis=1).max(axis=1)
    value = true_range.ewm(alpha=1.0 / period, adjust=False).mean().iloc[-1]
    return float(value) if pd.notna(value) else 0.0


def _ema_last_and_slope(df: pd.DataFrame, period: int = 50,
                        slope_bars: int = 5) -> tuple[float, float]:
    """(EMA at last row, EMA[last] - EMA[last-slope_bars])."""
    period = max(2, min(period, len(df)))
    closes = df["close"].astype(float)
    if _research_ema is not None:
        try:
            series = _research_ema(df, period)
            if not hasattr(series, "iloc"):  # maybe ema(series, period)
                series = _research_ema(closes, period)
            series = pd.Series(series).astype(float).reset_index(drop=True)
        except Exception:
            series = closes.ewm(span=period, adjust=False).mean()
    else:
        series = closes.ewm(span=period, adjust=False).mean()
    series = series.dropna()  # research EMA has a NaN warm-up period
    if len(series) == 0:
        return float(closes.iloc[-1]), 0.0
    last = float(series.iloc[-1])
    back = float(series.iloc[max(0, len(series) - 1 - slope_bars)])
    return last, last - back


@dataclass
class BreakoutParams:
    """Tunable breakout parameters.

    ``buffer_points``: close must clear the previous extreme by this many
    points.  ``min_body_atr``/``max_body_atr``: breakout candle body must be
    within ``[min, max] * ATR`` (rejects both weak and climax candles).
    ``min_range_atr``: candle range at least this * ATR.  ``require_trend``:
    enforce the bias/EMA-slope trend filter.  ``rr``: take-profit multiple
    of the risk distance.  ``sl_atr_buffer``: extra stop distance beyond the
    previous extreme, in ATRs.
    """
    buffer_points: float = 10.0
    min_body_atr: float = 0.3
    max_body_atr: float = 3.0
    min_range_atr: float = 0.5
    require_trend: bool = True
    rr: float = 2.0
    sl_atr_buffer: float = 0.1


_MIN_CANDLES = 16  # ATR(14) needs a little history to be meaningful


def previous_candle_signal(df: pd.DataFrame, cfg: Any, specs: SymbolSpecs,
                           params: BreakoutParams | None = None,
                           spread_points: float | None = None) -> Signal | None:
    """Evaluate the last closed candle for a previous-candle breakout.

    Uses only rows up to and including the last row.  ``params=None`` builds
    parameters from ``cfg`` (buffer from ``cfg.entry_buffer_points``); an
    explicit ``params`` takes precedence.  Returns ``None`` when any filter
    rejects the setup.  Quality is a weighted score in [0, 1]:
    0.30 breakout excess beyond the buffer (capped at 0.5 ATR),
    0.25 body/range ratio, 0.20 body size vs ATR (capped at 1 ATR),
    0.15 trend agreement (1.0 swing bias, 0.6 EMA-slope only),
    0.10 spread headroom ``1 - spread/max_spread`` (0.5 if spread unknown).
    """
    if df is None or len(df) < _MIN_CANDLES:
        return None
    d = df.reset_index(drop=True)
    if params is None:
        params = BreakoutParams(
            buffer_points=float(getattr(cfg, "entry_buffer_points", 10.0)))
    max_spread = float(getattr(cfg, "max_spread_points", 50.0))
    if spread_points is not None and spread_points > max_spread:
        return None
    if params.rr < float(getattr(cfg, "min_rr", 1.5)):
        return None

    last, prev = d.iloc[-1], d.iloc[-2]
    entry = float(last["close"])
    buffer_price = params.buffer_points * specs.point
    if entry > float(prev["high"]) + buffer_price and entry > float(last["open"]):
        direction = BUY
        excess = entry - float(prev["high"]) - buffer_price
    elif entry < float(prev["low"]) - buffer_price and entry < float(last["open"]):
        direction = SELL
        excess = float(prev["low"]) - buffer_price - entry
    else:
        return None
    s = sign(direction)

    atr_value = _atr_last(d, 14)
    if not (atr_value > 0):
        return None
    body = abs(entry - float(last["open"]))
    candle_range = float(last["high"]) - float(last["low"])
    if candle_range <= 0:
        return None
    if not (params.min_body_atr * atr_value <= body <= params.max_body_atr * atr_value):
        return None
    if candle_range < params.min_range_atr * atr_value:
        return None

    # Trend filter: confirmed-swing bias is decisive when non-zero,
    # otherwise fall back to the EMA50 slope over the last 5 candles.
    trend_score = 0.5
    trend_reason = "trend filter disabled"
    if params.require_trend:
        bias = market_bias(d, int(getattr(cfg, "swing_strength", 2)))
        if bias != 0:
            if bias != s:
                return None
            trend_score = 1.0
            trend_reason = f"M-structure bias {bias:+d} agrees with {direction}"
        else:
            _, slope = _ema_last_and_slope(d, 50, 5)
            if slope == 0 or (slope > 0) != (s > 0):
                return None
            trend_score = 0.6
            trend_reason = f"EMA50 slope {slope:+.4f} agrees with {direction}"

    # Stop beyond the previous candle's opposite extreme, at least 1 ATR
    # away, plus a small ATR buffer so the stop is not exactly on the level.
    if direction == BUY:
        stop_loss = min(float(prev["low"]), entry - atr_value) \
            - params.sl_atr_buffer * atr_value
    else:
        stop_loss = max(float(prev["high"]), entry + atr_value) \
            + params.sl_atr_buffer * atr_value
    risk_distance = abs(entry - stop_loss)
    if risk_distance <= 0:
        return None
    take_profit = entry + s * params.rr * risk_distance

    spread_score = 0.5 if spread_points is None else max(
        0.0, 1.0 - float(spread_points) / max_spread) if max_spread > 0 else 0.0
    quality = (
        0.30 * min(1.0, excess / (0.5 * atr_value))
        + 0.25 * (body / candle_range)
        + 0.20 * min(1.0, body / atr_value)
        + 0.15 * trend_score
        + 0.10 * spread_score
    )
    quality = max(0.0, min(1.0, quality))

    reasons = [
        f"last closed candle broke previous candle "
        f"{'high' if direction == BUY else 'low'} by "
        f"{(excess + buffer_price) / specs.point:.1f} points "
        f"(buffer {params.buffer_points:.1f})",
        f"body {body:.2f} = {body / atr_value:.2f} ATR, "
        f"range {candle_range:.2f} = {candle_range / atr_value:.2f} ATR",
        trend_reason,
        f"spread {spread_points if spread_points is not None else 'unknown'} "
        f"<= max {max_spread:.0f} points",
        f"SL beyond previous extreme, TP at {params.rr:.2f}R, "
        f"quality {quality:.2f}",
    ]
    return Signal(direction=direction, entry=entry, stop_loss=float(stop_loss),
                  take_profit=float(take_profit),
                  timestamp=last["time"] if "time" in d.columns else None,
                  strategy="previous_candle_breakout", quality=quality,
                  reasons=reasons, symbol=specs.symbol)


def scan_breakout_signals(df: pd.DataFrame, cfg: Any, specs: SymbolSpecs,
                          params: BreakoutParams | None = None) -> list[Signal]:
    """All breakout signals in ``df``, evaluated on growing prefixes.

    For each end index ``k`` the signal function sees only ``df.iloc[:k]``,
    so a signal stamped at candle ``k-1`` uses no information from candles
    ``>= k`` — this is the look-ahead-free way to scan history (backtests).
    Spread is unknown historically, so the spread filter is skipped here;
    callers must model spread costs separately.
    """
    if df is None or len(df) < _MIN_CANDLES:
        return []
    signals: list[Signal] = []
    for k in range(_MIN_CANDLES, len(df) + 1):
        signal = previous_candle_signal(df.iloc[:k], cfg, specs, params)
        if signal is not None:
            signals.append(signal)
    return signals
