"""Causal technical indicators (EMA, SMA, RSI, ATR, ADX, MACD, volatility).

Every indicator here uses only current and past bars — there is no
look-ahead — and warm-up periods are left as ``NaN`` rather than back-filled,
so strategies and backtests cannot accidentally trade on values that would
not have existed live.  RSI, ATR and ADX use Wilder's smoothing
(exponential smoothing with ``alpha = 1 / period``).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def _as_series(data: pd.Series | pd.DataFrame, column: str = "close") -> pd.Series:
    """Accept either a Series or a candle DataFrame (uses ``column``)."""
    if isinstance(data, pd.DataFrame):
        return pd.to_numeric(data[column], errors="coerce")
    return pd.to_numeric(data, errors="coerce")


def ema(series: pd.Series | pd.DataFrame, period: int = 20) -> pd.Series:
    """Exponential moving average; first ``period - 1`` values are NaN."""
    if period < 1:
        raise ValueError("period must be >= 1")
    values = _as_series(series)
    result = values.ewm(span=period, adjust=False, min_periods=period).mean()
    return result.rename(f"ema_{period}")


def sma(series: pd.Series | pd.DataFrame, period: int = 20) -> pd.Series:
    """Simple moving average; first ``period - 1`` values are NaN."""
    if period < 1:
        raise ValueError("period must be >= 1")
    values = _as_series(series)
    return values.rolling(period, min_periods=period).mean().rename(f"sma_{period}")


def rsi(series: pd.Series | pd.DataFrame, period: int = 14) -> pd.Series:
    """Relative Strength Index with Wilder smoothing (0-100).

    The first valid value is at index ``period`` (it needs ``period`` price
    changes); earlier values are NaN.  A flat series yields 50, a series
    with gains and no losses yields 100.
    """
    if period < 1:
        raise ValueError("period must be >= 1")
    close = _as_series(series)
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    result = 100.0 - 100.0 / (1.0 + rs)
    result = result.where(avg_loss != 0.0, 100.0)
    result = result.where(~((avg_gain == 0.0) & (avg_loss == 0.0)), 50.0)
    result.iloc[:period] = np.nan
    return result.rename(f"rsi_{period}")


def true_range(df: pd.DataFrame) -> pd.Series:
    """True range: max of (high-low, |high-prev close|, |low-prev close|)."""
    high = pd.to_numeric(df["high"], errors="coerce")
    low = pd.to_numeric(df["low"], errors="coerce")
    prev_close = pd.to_numeric(df["close"], errors="coerce").shift(1)
    ranges = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    )
    return ranges.max(axis=1).rename("true_range")


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Average True Range with Wilder smoothing; warm-up values are NaN."""
    if period < 1:
        raise ValueError("period must be >= 1")
    tr = true_range(df)
    result = tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    result.iloc[: period - 1] = np.nan
    return result.rename(f"atr_{period}")


def adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Average Directional Index (Wilder), 0-100 trend-strength measure.

    ADX itself is a smoothed average of DX, so roughly ``2 * period`` bars
    are needed before the first meaningful value; earlier values are NaN.
    Direction must be judged separately (e.g. EMA slope): ADX only measures
    strength, not whether the trend is up or down.
    """
    if period < 1:
        raise ValueError("period must be >= 1")
    high = pd.to_numeric(df["high"], errors="coerce")
    low = pd.to_numeric(df["low"], errors="coerce")
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = pd.Series(
        np.where((up_move > down_move) & (up_move > 0), up_move, 0.0), index=df.index
    )
    minus_dm = pd.Series(
        np.where((down_move > up_move) & (down_move > 0), down_move, 0.0), index=df.index
    )
    alpha = 1.0 / period
    smoothed_tr = true_range(df).ewm(alpha=alpha, adjust=False, min_periods=period).mean()
    plus_di = 100.0 * plus_dm.ewm(alpha=alpha, adjust=False, min_periods=period).mean() / smoothed_tr
    minus_di = 100.0 * minus_dm.ewm(alpha=alpha, adjust=False, min_periods=period).mean() / smoothed_tr
    di_sum = (plus_di + minus_di).replace(0.0, np.nan)
    dx = 100.0 * (plus_di - minus_di).abs() / di_sum
    result = dx.ewm(alpha=alpha, adjust=False, min_periods=period).mean()
    warmup = min(len(result), 2 * period - 2)
    if warmup > 0:
        result.iloc[:warmup] = np.nan
    return result.rename(f"adx_{period}")


def macd(
    df: pd.DataFrame | pd.Series,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> pd.DataFrame:
    """MACD line, signal line and histogram as a DataFrame.

    Columns: ``macd``, ``signal``, ``hist``.  Warm-up rows (before the slow
    EMA / signal EMA have enough data) are NaN.
    """
    if fast < 1 or slow <= fast or signal < 1:
        raise ValueError("require 1 <= fast < slow and signal >= 1")
    close = _as_series(df)
    macd_line = (
        close.ewm(span=fast, adjust=False, min_periods=fast).mean()
        - close.ewm(span=slow, adjust=False, min_periods=slow).mean()
    )
    signal_line = macd_line.ewm(span=signal, adjust=False, min_periods=signal).mean()
    out = pd.DataFrame(
        {"macd": macd_line, "signal": signal_line, "hist": macd_line - signal_line},
        index=close.index,
    )
    out.iloc[: slow - 1, :] = np.nan
    out.iloc[slow - 1: slow + signal - 2, 1:] = np.nan
    return out


def rolling_stdev(series: pd.Series | pd.DataFrame, window: int = 20) -> pd.Series:
    """Rolling standard deviation of a series (sample stdev, ddof=1)."""
    if window < 2:
        raise ValueError("window must be >= 2")
    values = _as_series(series)
    return values.rolling(window, min_periods=window).std().rename(f"stdev_{window}")


def historical_volatility(
    series: pd.Series | pd.DataFrame,
    window: int = 20,
    periods_per_year: float = 252.0,
) -> pd.Series:
    """Annualised volatility from log returns over ``window`` bars.

    ``periods_per_year`` must match the bar timeframe for a meaningful
    annualisation (252 for daily bars; e.g. 252*23*60 for M1 gold bars).
    With the default it is a per-252-bar figure, useful for comparisons.
    """
    if window < 2:
        raise ValueError("window must be >= 2")
    close = _as_series(series)
    log_returns = np.log(close / close.shift(1))
    result = log_returns.rolling(window, min_periods=window).std() * np.sqrt(periods_per_year)
    return result.rename(f"volatility_{window}")


def momentum(series: pd.Series | pd.DataFrame, period: int = 14) -> pd.Series:
    """Fractional price change over ``period`` bars (0.01 = +1%)."""
    if period < 1:
        raise ValueError("period must be >= 1")
    close = _as_series(series)
    return (close / close.shift(period) - 1.0).rename(f"momentum_{period}")


def add_indicators(df: pd.DataFrame, cfg: Any = None) -> pd.DataFrame:
    """Return a copy of ``df`` with standard indicator columns added.

    Added columns: ``returns_1``, ``ema_20``, ``ema_50``, ``ema_200``,
    ``sma_20``, ``rsi_14``, ``atr_<p>``, ``adx_14``, ``macd``,
    ``macd_signal``, ``macd_hist``, ``stdev_20``, ``volatility_20`` and
    ``momentum_14``, where ``<p>`` is ``cfg.atr_period`` when a config object
    (or dict) is supplied, else 14.  All values are causal with NaN warm-up.
    """
    atr_period = 14
    if cfg is not None:
        atr_period = int(cfg.get("atr_period", 14) if isinstance(cfg, dict)
                         else getattr(cfg, "atr_period", 14))
    out = df.copy()
    close = pd.to_numeric(out["close"], errors="coerce")
    out["returns_1"] = close.pct_change()
    out["ema_20"] = ema(close, 20)
    out["ema_50"] = ema(close, 50)
    out["ema_200"] = ema(close, 200)
    out["sma_20"] = sma(close, 20)
    out["rsi_14"] = rsi(close, 14)
    out[f"atr_{atr_period}"] = atr(out, atr_period)
    out["adx_14"] = adx(out, 14)
    macd_frame = macd(out)
    out["macd"] = macd_frame["macd"]
    out["macd_signal"] = macd_frame["signal"]
    out["macd_hist"] = macd_frame["hist"]
    out["stdev_20"] = rolling_stdev(close.pct_change(), 20)
    out["volatility_20"] = historical_volatility(close, 20)
    out["momentum_14"] = momentum(close, 14)
    return out


__all__ = [
    "add_indicators",
    "adx",
    "atr",
    "ema",
    "historical_volatility",
    "macd",
    "momentum",
    "rolling_stdev",
    "rsi",
    "sma",
    "true_range",
]
