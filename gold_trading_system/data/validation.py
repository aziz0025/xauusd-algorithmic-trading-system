"""Data-quality validation for candle and tick frames.

Reports are plain JSON-serialisable dicts so they can be embedded in
backtest/research reports.  ``ok`` is ``False`` only for genuine corruption
(duplicates, non-monotonic timestamps, impossible OHLC, non-positive
prices, crossed bid/ask).  Time gaps do **not** fail validation: gold does
not trade over weekends and holidays, so gaps are reported for inspection
rather than treated as errors.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .ingestion import TIMEFRAME_MINUTES
from .tick_processor import spread_series

_MAX_GAPS_REPORTED = 100


def _iso(value: Any) -> str | None:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    stamp = pd.Timestamp(value)
    return None if pd.isna(stamp) else stamp.isoformat()


def _expected_delta(df: pd.DataFrame, timeframe: str | None) -> pd.Timedelta | None:
    """Expected bar spacing from ``timeframe`` or the median observed diff."""
    if timeframe is not None:
        minutes = TIMEFRAME_MINUTES.get(str(timeframe).upper())
        if minutes:
            return pd.Timedelta(minutes=minutes)
        try:
            return pd.tseries.frequencies.to_offset(timeframe).nanos * pd.Timedelta(1, "ns")  # type: ignore[attr-defined]
        except Exception:
            return None
    if len(df) < 3:
        return None
    diffs = df["time"].diff().dropna()
    positive = diffs[diffs > pd.Timedelta(0)]
    if positive.empty:
        return None
    # Median spacing: robust to weekend gaps dominating a mean.
    return positive.median()


def detect_gaps(df: pd.DataFrame, timeframe: str | None = None) -> list[dict[str, Any]]:
    """Detect missing-bar gaps in a candle frame.

    A gap is any spacing greater than 1.5x the expected bar interval
    (from ``timeframe`` such as ``"M1"``, or inferred as the median spacing
    when ``timeframe`` is ``None``).  Each gap is reported as
    ``{"start", "end", "missing_bars"}`` with ISO timestamps; at most
    100 gaps are returned.  Weekend/holiday gaps will appear here — that is
    expected for XAUUSD and not by itself a data error.
    """
    if len(df) < 2 or "time" not in df.columns:
        return []
    expected = _expected_delta(df, timeframe)
    if expected is None or expected <= pd.Timedelta(0):
        return []
    times = pd.to_datetime(df["time"], utc=True, errors="coerce")
    diffs = times.diff()
    gaps: list[dict[str, Any]] = []
    threshold = expected * 1.5
    for idx in np.flatnonzero((diffs > threshold).to_numpy()):
        missing = int(round(diffs.iloc[idx] / expected)) - 1
        gaps.append(
            {
                "start": _iso(times.iloc[idx - 1]),
                "end": _iso(times.iloc[idx]),
                "missing_bars": max(missing, 1),
            }
        )
        if len(gaps) >= _MAX_GAPS_REPORTED:
            break
    return gaps


def validate_candles(df: pd.DataFrame, timeframe: str | None = None) -> dict[str, Any]:
    """Validate a candle frame and return a JSON-serialisable report.

    Keys: ``rows``, ``duplicates`` (repeated timestamps), ``non_monotonic``
    (timestamps not strictly increasing), ``missing_bars_estimate`` (sum of
    missing bars across detected gaps), ``invalid_ohlc`` (high/low
    inconsistent with open/close), ``non_positive`` (any OHLC <= 0),
    ``gaps``, ``start``, ``end`` and ``ok``.
    """
    rows = int(len(df))
    if rows == 0:
        return {
            "rows": 0, "duplicates": 0, "non_monotonic": 0,
            "missing_bars_estimate": 0, "invalid_ohlc": 0, "non_positive": 0,
            "gaps": [], "start": None, "end": None, "ok": False,
        }
    times = pd.to_datetime(df["time"], utc=True, errors="coerce")
    duplicates = int(times.duplicated(keep="first").sum())
    diffs = times.diff()
    non_monotonic = int((diffs <= pd.Timedelta(0)).sum())
    o, h, l, c = (pd.to_numeric(df[col], errors="coerce")
                  for col in ("open", "high", "low", "close"))
    invalid_ohlc = int(
        ((h < pd.concat([o, c], axis=1).max(axis=1))
         | (l > pd.concat([o, c], axis=1).min(axis=1))
         | (h < l)).fillna(False).sum()
    )
    non_positive = int(((o <= 0) | (h <= 0) | (l <= 0) | (c <= 0)).fillna(False).sum())
    gaps = detect_gaps(df, timeframe)
    ok = (
        duplicates == 0 and non_monotonic == 0
        and invalid_ohlc == 0 and non_positive == 0
        and int(times.isna().sum()) == 0
    )
    return {
        "rows": rows,
        "duplicates": duplicates,
        "non_monotonic": non_monotonic,
        "missing_bars_estimate": int(sum(g["missing_bars"] for g in gaps)),
        "invalid_ohlc": invalid_ohlc,
        "non_positive": non_positive,
        "gaps": gaps,
        "start": _iso(times.min()),
        "end": _iso(times.max()),
        "ok": bool(ok),
    }


def validate_ticks(df: pd.DataFrame) -> dict[str, Any]:
    """Validate a tick frame and return a JSON-serialisable report.

    Keys: ``rows``, ``duplicates``, ``bid_gt_ask`` (crossed quotes),
    ``non_positive`` (bid or ask <= 0), ``non_monotonic``,
    ``spread_mean`` / ``spread_max`` (price units) and ``ok``.
    """
    rows = int(len(df))
    if rows == 0:
        return {
            "rows": 0, "duplicates": 0, "bid_gt_ask": 0, "non_positive": 0,
            "non_monotonic": 0, "spread_mean": 0.0, "spread_max": 0.0, "ok": False,
        }
    times = pd.to_datetime(df["time"], utc=True, errors="coerce")
    bid = pd.to_numeric(df["bid"], errors="coerce")
    ask = pd.to_numeric(df["ask"], errors="coerce")
    spreads = spread_series(df)
    duplicates = int(times.duplicated(keep="first").sum())
    # Identical timestamps are normal for ticks (several per second), so
    # only a strictly decreasing timestamp counts as non-monotonic here.
    non_monotonic = int((times.diff() < pd.Timedelta(0)).sum())
    bid_gt_ask = int((bid > ask).fillna(False).sum())
    non_positive = int(((bid <= 0) | (ask <= 0)).fillna(False).sum())
    ok = bid_gt_ask == 0 and non_positive == 0 and non_monotonic == 0
    return {
        "rows": rows,
        "duplicates": duplicates,
        "bid_gt_ask": bid_gt_ask,
        "non_positive": non_positive,
        "non_monotonic": non_monotonic,
        "spread_mean": float(spreads.mean()) if spreads.notna().any() else 0.0,
        "spread_max": float(spreads.max()) if spreads.notna().any() else 0.0,
        "ok": bool(ok),
    }


__all__ = ["detect_gaps", "validate_candles", "validate_ticks"]
