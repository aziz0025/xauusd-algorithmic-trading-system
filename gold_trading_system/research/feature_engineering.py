"""Causal ML features and (separately) forward-looking labels.

:func:`build_features` produces features that use only current/past bars and
are therefore safe for training and live inference alike.
:func:`make_labels` is the *only* forward-looking function here: labels are
derived from future prices by design and must never be fed back as features.
Keeping the two in separate functions (and separate DataFrames) makes
look-ahead leakage structurally difficult.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .market_analysis import adx, atr, ema, historical_volatility, macd, momentum, rsi
from .regime_detection import REGIME_CODES, classify_regimes
from .statistical_analysis import SESSIONS, session_of

#: Feature columns produced by :func:`build_features`, in order.  The output
#: frame additionally carries a leading ``time`` column (not a feature).
FEATURE_COLUMNS: list[str] = [
    "returns_1", "returns_5", "returns_15",
    "atr_norm", "rsi_14", "adx_14",
    "ema20_dist_atr", "ema50_dist_atr", "macd_hist_norm",
    "momentum_14", "volatility_20",
    "range_norm", "body_norm", "spread_norm",
    "hour_sin", "hour_cos", "day_of_week",
    "session_asian", "session_london", "session_new_york",
    "session_london_new_york_overlap", "session_off_hours",
    "regime_code",
]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build causal features from candles; returns ``time`` + FEATURE_COLUMNS.

    Distances are normalised by ATR so features are comparable across
    volatility regimes; ``atr_norm`` is ATR/close.  Session is one-hot
    encoded as 0/1 numeric columns.  Warm-up rows contain NaN (indicators
    not yet available) and should be dropped before training.
    """
    close = pd.to_numeric(df["close"], errors="coerce")
    open_ = pd.to_numeric(df["open"], errors="coerce")
    high = pd.to_numeric(df["high"], errors="coerce")
    low = pd.to_numeric(df["low"], errors="coerce")
    atr_values = atr(df, 14)
    safe_atr = atr_values.replace(0.0, np.nan)
    times = pd.to_datetime(df["time"], utc=True, errors="coerce")
    sessions = pd.Series(
        [session_of(t) if pd.notna(t) else "off_hours" for t in times], index=df.index
    )
    regimes = classify_regimes(df)
    spread = (
        pd.to_numeric(df["spread"], errors="coerce")
        if "spread" in df.columns
        else pd.Series(np.nan, index=df.index)
    )
    hour = times.dt.hour + times.dt.minute / 60.0

    features = pd.DataFrame(index=df.index)
    features["time"] = times
    features["returns_1"] = close.pct_change(1)
    features["returns_5"] = close.pct_change(5)
    features["returns_15"] = close.pct_change(15)
    features["atr_norm"] = atr_values / close
    features["rsi_14"] = rsi(close, 14)
    features["adx_14"] = adx(df, 14)
    features["ema20_dist_atr"] = (close - ema(close, 20)) / safe_atr
    features["ema50_dist_atr"] = (close - ema(close, 50)) / safe_atr
    features["macd_hist_norm"] = macd(df)["hist"] / safe_atr
    features["momentum_14"] = momentum(close, 14)
    features["volatility_20"] = historical_volatility(close, 20)
    features["range_norm"] = (high - low) / safe_atr
    features["body_norm"] = (close - open_) / safe_atr
    features["spread_norm"] = spread / safe_atr
    features["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    features["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
    features["day_of_week"] = times.dt.dayofweek.astype(float)
    for session in SESSIONS:
        features[f"session_{session}"] = (sessions == session).astype(float)
    features["regime_code"] = regimes.map(REGIME_CODES).astype(float)
    return features[["time"] + FEATURE_COLUMNS].reset_index(drop=True)


def make_labels(
    df: pd.DataFrame, horizon: int = 15, threshold_atr: float = 0.5
) -> pd.DataFrame:
    """Forward-return labels — **look-ahead by design, never a feature**.

    For each bar, ``forward_return`` is the fractional close change over the
    next ``horizon`` bars.  ``label`` is ``1`` when the forward move exceeds
    ``threshold_atr`` x current ATR (in return terms), ``-1`` when it falls
    below the negative threshold, else ``0``.  The final ``horizon`` rows
    have NaN ``forward_return``/``label`` because their future is unknown,
    and ATR warm-up rows at the start have NaN ``label``.
    Align with :func:`build_features` output on ``time`` and drop NaNs.
    """
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    if threshold_atr < 0:
        raise ValueError("threshold_atr must be >= 0")
    close = pd.to_numeric(df["close"], errors="coerce")
    atr_values = atr(df, 14)
    forward_return = close.shift(-horizon) / close - 1.0
    threshold = threshold_atr * atr_values / close
    label = pd.Series(0.0, index=df.index)
    label = label.mask(forward_return > threshold, 1.0)
    label = label.mask(forward_return < -threshold, -1.0)
    label = label.where(forward_return.notna() & threshold.notna(), np.nan)
    return pd.DataFrame(
        {
            "time": pd.to_datetime(df["time"], utc=True, errors="coerce"),
            "forward_return": forward_return,
            "label": label,
        }
    ).reset_index(drop=True)


__all__ = ["FEATURE_COLUMNS", "build_features", "make_labels"]
