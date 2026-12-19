"""Causal market-regime classification.

Each bar is labelled one of ``trend_up``, ``trend_down``, ``range``,
``high_volatility``, ``low_volatility`` or ``breakout`` using only current
and past data (rolling ATR percentiles, never full-sample statistics), so
regime labels can be used in backtests without look-ahead bias.

Documented thresholds (applied in this priority order):

1. ``breakout`` — close breaks the prior 20-bar high/low (excluding the
   current bar) **and** ATR is at or above its rolling 70th percentile.
2. ``high_volatility`` — ATR at or above its rolling 90th percentile
   (rolling window 100 bars, minimum 20).
3. ``low_volatility`` — ATR at or below its rolling 10th percentile.
4. ``trend_up`` / ``trend_down`` — ADX(14) >= 25 with EMA20 above / below
   EMA50.
5. ``range`` — everything else, including warm-up bars where ADX/ATR are
   not yet available.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .market_analysis import adx, atr, ema

REGIMES: tuple[str, ...] = (
    "trend_up", "trend_down", "range",
    "high_volatility", "low_volatility", "breakout",
)

#: Numeric codes for the regimes (used by feature engineering / ML).
REGIME_CODES: dict[str, int] = {name: i for i, name in enumerate(REGIMES)}

ADX_TREND_THRESHOLD = 25.0
ATR_HIGH_PERCENTILE = 0.90
ATR_LOW_PERCENTILE = 0.10
BREAKOUT_ATR_PERCENTILE = 0.70
BREAKOUT_LOOKBACK = 20
ATR_PERCENTILE_WINDOW = 100


def classify_regimes(
    df: pd.DataFrame,
    adx_period: int = 14,
    atr_period: int = 14,
    percentile_window: int = ATR_PERCENTILE_WINDOW,
) -> pd.Series:
    """Return a Series of regime labels aligned with ``df`` (causal)."""
    labels = pd.Series("range", index=df.index, name="regime", dtype=object)
    if len(df) == 0:
        return labels
    close = pd.to_numeric(df["close"], errors="coerce")
    high = pd.to_numeric(df["high"], errors="coerce")
    low = pd.to_numeric(df["low"], errors="coerce")

    atr_values = atr(df, atr_period)
    # Causal rolling percentile rank of current ATR within the trailing
    # window (current bar included, no future bars).
    atr_pct = atr_values.rolling(
        percentile_window, min_periods=min(20, percentile_window)
    ).rank(pct=True)
    adx_values = adx(df, adx_period)
    ema_fast = ema(close, 20)
    ema_slow = ema(close, 50)

    prior_high = high.shift(1).rolling(BREAKOUT_LOOKBACK, min_periods=BREAKOUT_LOOKBACK).max()
    prior_low = low.shift(1).rolling(BREAKOUT_LOOKBACK, min_periods=BREAKOUT_LOOKBACK).min()
    breakout = ((close > prior_high) | (close < prior_low)) & (
        atr_pct >= BREAKOUT_ATR_PERCENTILE
    )
    high_vol = atr_pct >= ATR_HIGH_PERCENTILE
    low_vol = atr_pct <= ATR_LOW_PERCENTILE
    trending = adx_values >= ADX_TREND_THRESHOLD
    trend_up = trending & (ema_fast > ema_slow)
    trend_down = trending & (ema_fast < ema_slow)

    # Apply lowest priority first so higher-priority labels overwrite.
    labels = labels.mask(trend_up.fillna(False), "trend_up")
    labels = labels.mask(trend_down.fillna(False), "trend_down")
    labels = labels.mask(low_vol.fillna(False), "low_volatility")
    labels = labels.mask(high_vol.fillna(False), "high_volatility")
    labels = labels.mask(breakout.fillna(False), "breakout")
    return labels


def current_regime(df: pd.DataFrame) -> str:
    """Return the regime label of the most recent bar (``"range"`` if empty)."""
    if df is None or len(df) == 0:
        return "range"
    return str(classify_regimes(df).iloc[-1])


__all__ = ["REGIMES", "REGIME_CODES", "classify_regimes", "current_regime"]
