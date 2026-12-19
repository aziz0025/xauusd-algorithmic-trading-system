"""Resampling, tick aggregation, timezone handling and merging of candles.

All frames use the canonical schema from :mod:`.ingestion`.  Remember that
``tick_volume`` counts price updates per bar — it is **not** real traded
volume (spot XAUUSD has no centralised volume); aggregating it only yields
the number of ticks in the larger bar.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .ingestion import TIMEFRAMES


def _resolve_freq(timeframe: str) -> str:
    """Map an MT5 timeframe name (``"M15"``) to a pandas frequency.

    Unknown values are passed through unchanged so callers may also supply a
    raw pandas frequency string such as ``"15min"``.
    """
    return TIMEFRAMES.get(str(timeframe).upper(), str(timeframe))


def ensure_utc(df: pd.DataFrame, source_tz: str | None = None) -> pd.DataFrame:
    """Return a copy whose ``time`` column is UTC timezone-aware.

    If ``time`` is timezone-naive it is interpreted as wall-clock time in
    ``source_tz`` (or UTC when ``source_tz`` is ``None``) and converted to
    UTC.  This matters for MetaTrader exports, which are stamped in broker
    server time (often UTC+2/+3), not UTC.  Already-aware timestamps are
    simply converted to UTC.  Ambiguous/nonexistent local times during DST
    transitions are shifted forward / inferred by pandas.
    """
    out = df.copy()
    times = pd.to_datetime(out["time"], errors="coerce")
    if getattr(times.dtype, "tz", None) is None:
        times = times.dt.tz_localize(
            source_tz or "UTC", ambiguous="infer", nonexistent="shift_forward"
        )
    out["time"] = times.dt.tz_convert("UTC")
    return out


def resample_candles(df: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    """Resample candles to a higher ``timeframe`` (e.g. M1 -> M15).

    Open/high/low/close aggregate as first/max/min/last, ``tick_volume``
    (and ``real_volume`` when present) are summed, ``spread`` is averaged.
    Empty bins (weekends, holidays) are dropped rather than forward-filled,
    so no synthetic bars are invented.  Bar timestamps are left-labelled
    (bar open time), matching MetaTrader convention.
    """
    if df.empty:
        return df.copy().reset_index(drop=True)
    # Fast path for standard timeframes on sorted UTC data (hot loop when
    # the backtester resamples M1 -> M5/M15 for every bar). Falls back to
    # the pandas implementation below for anything unusual.
    _minutes = {"M1": 1, "M5": 5, "M15": 15, "M30": 30, "H1": 60, "H4": 240, "D1": 1440}
    _tf = str(timeframe).upper()
    if _tf in _minutes and "time" in df.columns:
        try:
            times = pd.to_datetime(df["time"], utc=True)
            ns = times.to_numpy(dtype="datetime64[ns]").astype("int64")
            if len(ns) and bool((np.diff(ns) >= 0).all()):
                step = _minutes[_tf] * 60 * 1_000_000_000
                bins = (ns // step) * step
                uniq, first_idx, inverse = np.unique(
                    bins, return_index=True, return_inverse=True)
                last_idx = np.empty(len(uniq), dtype=int)
                last_idx[inverse] = np.arange(len(df))
                out = {"time": pd.to_datetime(uniq, utc=True),
                       "open": df["open"].to_numpy(dtype=float)[first_idx],
                       "high": np.maximum.reduceat(df["high"].to_numpy(dtype=float), first_idx),
                       "low": np.minimum.reduceat(df["low"].to_numpy(dtype=float), first_idx),
                       "close": df["close"].to_numpy(dtype=float)[last_idx]}
                # reduceat needs contiguous groups: data is sorted, bins are
                # non-decreasing, so groups are contiguous. Guard anyway:
                if bool((np.diff(inverse) < 0).any()):
                    raise ValueError("non-contiguous bins")
                for col in ("tick_volume", "real_volume"):
                    if col in df.columns:
                        out[col] = np.add.reduceat(
                            df[col].fillna(0).to_numpy(dtype=float), first_idx)
                if "spread" in df.columns:
                    counts = np.bincount(inverse).astype(float)
                    out["spread"] = np.add.reduceat(
                        df["spread"].fillna(0).to_numpy(dtype=float), first_idx) / counts
                return pd.DataFrame(out)
        except (TypeError, ValueError, KeyError):
            pass
    freq = _resolve_freq(timeframe)
    work = ensure_utc(df).sort_values("time", kind="stable")
    indexed = work.set_index("time")
    agg: dict[str, str] = {
        "open": "first", "high": "max", "low": "min", "close": "last",
    }
    if "tick_volume" in indexed.columns:
        agg["tick_volume"] = "sum"
    if "real_volume" in indexed.columns:
        agg["real_volume"] = "sum"
    if "spread" in indexed.columns:
        agg["spread"] = "mean"
    resampled = indexed.resample(freq, label="left", closed="left").agg(agg)
    resampled = resampled.dropna(subset=["open", "high", "low", "close"])
    return resampled.reset_index()


def ticks_to_candles(ticks: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    """Aggregate ticks into candles of ``timeframe``.

    OHLC are computed from the **mid price** ``(bid + ask) / 2`` so the bar
    is not biased to one side of the spread; execution modelling must still
    use bid/ask separately.  ``tick_volume`` is the number of ticks in the
    bar (an activity count, not traded volume), ``spread`` is the mean
    ``ask - bid``, and ``real_volume`` is added (sum of tick ``volume``)
    only when the ticks carry non-zero volume.
    """
    columns = ["time", "open", "high", "low", "close", "tick_volume", "spread"]
    if ticks.empty:
        empty = pd.DataFrame(columns=columns)
        empty["time"] = pd.to_datetime(empty["time"], utc=True)
        return empty
    freq = _resolve_freq(timeframe)
    work = ensure_utc(ticks).sort_values("time", kind="stable").copy()
    work["mid"] = (work["bid"] + work["ask"]) / 2.0
    work["spread"] = work["ask"] - work["bid"]
    grouped = work.set_index("time").resample(freq, label="left", closed="left")
    candles = grouped.agg(
        open=("mid", "first"),
        high=("mid", "max"),
        low=("mid", "min"),
        close=("mid", "last"),
        tick_volume=("mid", "size"),
        spread=("spread", "mean"),
    )
    if "volume" in work.columns and float(work["volume"].fillna(0).abs().sum()) > 0:
        candles["real_volume"] = grouped["volume"].sum()
    candles = candles.dropna(subset=["open", "high", "low", "close"])
    candles["tick_volume"] = candles["tick_volume"].astype(float)
    return candles.reset_index()


def merge_candles(old: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """Merge two candle frames, de-duplicating by ``time`` (keep last).

    Rows from ``new`` win over rows from ``old`` with the same timestamp,
    which is the right semantics when re-downloading a corrected bar.  The
    result is sorted by time with a fresh RangeIndex.
    """
    frames = [f for f in (old, new) if f is not None and len(f) > 0]
    if not frames:
        base = old if old is not None else new
        return (base.copy() if base is not None else pd.DataFrame()).reset_index(drop=True)
    combined = pd.concat([ensure_utc(f) for f in frames], ignore_index=True)
    combined = combined.drop_duplicates(subset="time", keep="last")
    return combined.sort_values("time", kind="stable").reset_index(drop=True)


__all__ = ["ensure_utc", "merge_candles", "resample_candles", "ticks_to_candles"]
