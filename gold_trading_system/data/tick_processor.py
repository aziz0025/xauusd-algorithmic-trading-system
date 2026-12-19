"""Spread helpers for tick and candle frames.

Spread is handled in price units internally (``ask - bid``) and converted to
broker points (``spread / point``) only for comparison against limits such
as ``max_spread_points``.  For XAUUSD with ``point = 0.01``, a spread of
0.25 in price is 25 points.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def spread_series(df: pd.DataFrame) -> pd.Series:
    """Return the spread (price units) for each row of ``df``.

    Uses ``ask - bid`` when both columns exist (tick data), otherwise the
    ``spread`` column (candle data).  Returns an all-NaN series aligned with
    ``df`` when neither is available, so callers can treat "unknown spread"
    uniformly instead of crashing.
    """
    if "bid" in df.columns and "ask" in df.columns:
        return (pd.to_numeric(df["ask"], errors="coerce")
                - pd.to_numeric(df["bid"], errors="coerce")).rename("spread")
    if "spread" in df.columns:
        return pd.to_numeric(df["spread"], errors="coerce").rename("spread")
    return pd.Series(np.nan, index=df.index, name="spread", dtype=float)


def spread_points(df: pd.DataFrame, point: float) -> pd.Series:
    """Return the spread expressed in broker points (``spread / point``)."""
    if point <= 0:
        raise ValueError(f"point must be positive, got {point!r}")
    return (spread_series(df) / float(point)).rename("spread_points")


def add_spread_column(df: pd.DataFrame, point: float | None = None) -> pd.DataFrame:
    """Return a copy of ``df`` with ``spread`` (and optionally points) added.

    When ``point`` is given, a ``spread_points`` column is added as well.
    The input frame is not modified.
    """
    out = df.copy()
    out["spread"] = spread_series(df).to_numpy()
    if point is not None:
        out["spread_points"] = spread_points(df, point).to_numpy()
    return out


__all__ = ["add_spread_column", "spread_points", "spread_series"]
