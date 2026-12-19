"""Chronological splits and walk-forward validation.

Walk-forward windows use an **expanding** training window: the first
``train_frac`` of the data is the initial training set, the remainder
is divided into ``n_windows`` consecutive test segments, and each
subsequent training set expands to include all data before its test
segment.  Data is never shuffled -- time order is sacred.
"""
from __future__ import annotations

from typing import Any, Callable, Optional

import pandas as pd

try:
    from .optimizer import robust_score
except ImportError:  # pragma: no cover
    from gold_trading_system.optimization.optimizer import robust_score


def chronological_split(
    df: pd.DataFrame, train_frac: float = 0.6, val_frac: float = 0.2
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split into (train, validation, test) in time order.

    The test set is the remainder (``1 - train_frac - val_frac``).
    """
    if not (0 < train_frac < 1) or not (0 <= val_frac < 1) or train_frac + val_frac >= 1:
        raise ValueError("need 0 < train_frac, 0 <= val_frac, train_frac + val_frac < 1")
    n = len(df)
    train_end = int(n * train_frac)
    val_end = train_end + int(n * val_frac)
    return df.iloc[:train_end], df.iloc[train_end:val_end], df.iloc[val_end:]


def walk_forward_windows(
    df: pd.DataFrame, n_windows: int = 4, train_frac: float = 0.7
) -> list[tuple[pd.DataFrame, pd.DataFrame]]:
    """Expanding-window (train, test) pairs; see module docstring."""
    if n_windows < 1:
        raise ValueError("n_windows must be >= 1")
    if not (0 < train_frac < 1):
        raise ValueError("train_frac must be in (0, 1)")
    n = len(df)
    initial_train = int(n * train_frac)
    remaining = n - initial_train
    if initial_train < 1 or remaining < n_windows:
        raise ValueError(
            f"not enough rows ({n}) for train_frac={train_frac} and {n_windows} windows"
        )
    windows = []
    for w in range(n_windows):
        test_start = initial_train + (remaining * w) // n_windows
        test_end = initial_train + (remaining * (w + 1)) // n_windows
        windows.append((df.iloc[:test_start], df.iloc[test_start:test_end]))
    return windows


def _unpack(result: Any) -> tuple[Optional[dict], dict]:
    """Accept (in, oos), {'in_sample':..,'out_of_sample':..} or just oos."""
    if isinstance(result, (tuple, list)) and len(result) == 2:
        return result[0], result[1] or {}
    if isinstance(result, dict) and ("out_of_sample" in result or "in_sample" in result):
        return result.get("in_sample"), result.get("out_of_sample") or {}
    return None, result or {}


def _mean(values: list[float]) -> Optional[float]:
    return float(sum(values) / len(values)) if values else None


def run_walk_forward(
    df: pd.DataFrame,
    evaluate_fn: Callable[[pd.DataFrame, pd.DataFrame], Any],
    n_windows: int = 4,
    train_frac: float = 0.7,
) -> dict:
    """Run walk-forward validation.

    ``evaluate_fn(train_df, test_df)`` returns either an out-of-sample
    summary dict, an ``(in_sample, out_of_sample)`` pair, or a dict with
    ``in_sample``/``out_of_sample`` keys.  Returns per-window results,
    an aggregate over out-of-sample windows, and ``oos_degradation``:
    the relative profit-factor drop from in-sample to out-of-sample
    (``(pf_in - pf_oos) / pf_in``; positive means degradation, ``None``
    when in-sample summaries were not provided).
    """
    windows = walk_forward_windows(df, n_windows=n_windows, train_frac=train_frac)
    per_window = []
    for idx, (train_df, test_df) in enumerate(windows):
        in_sample, out_sample = _unpack(evaluate_fn(train_df, test_df))
        per_window.append(
            {
                "window": idx,
                "train_rows": len(train_df),
                "test_rows": len(test_df),
                "in_sample": in_sample,
                "out_of_sample": out_sample,
                "score": robust_score(out_sample),
            }
        )

    oos = [w["out_of_sample"] for w in per_window]
    in_sample = [w["in_sample"] for w in per_window if w["in_sample"]]
    total_gross_profit = sum(float(s.get("gross_profit") or 0.0) for s in oos)
    total_gross_loss = sum(float(s.get("gross_loss") or 0.0) for s in oos)
    aggregate = {
        "windows": len(per_window),
        "total_trades": int(sum(int(s.get("total_trades") or 0) for s in oos)),
        "net_profit": float(sum(float(s.get("net_profit") or 0.0) for s in oos)),
        # Pooled profit factor from summed gross figures when available.
        "profit_factor": (
            total_gross_profit / total_gross_loss if total_gross_loss > 0 else None
        ),
        "mean_profit_factor": _mean(
            [float(s["profit_factor"]) for s in oos if s.get("profit_factor") is not None]
        ),
        "mean_expectancy": _mean([float(s.get("expectancy") or 0.0) for s in oos]),
        "mean_max_drawdown_pct": _mean(
            [float(s.get("max_drawdown_pct") or 0.0) for s in oos]
        ),
        "worst_max_drawdown_pct": max(
            (float(s.get("max_drawdown_pct") or 0.0) for s in oos), default=0.0
        ),
        "mean_score": _mean([w["score"] for w in per_window]),
        "profitable_windows": int(
            sum(1 for s in oos if float(s.get("net_profit") or 0.0) > 0)
        ),
    }

    degradation: Optional[float] = None
    in_pf = _mean(
        [float(s["profit_factor"]) for s in in_sample if s.get("profit_factor") is not None]
    )
    oos_pf = aggregate["mean_profit_factor"]
    if in_pf and oos_pf is not None:
        degradation = float((in_pf - oos_pf) / in_pf)

    return {
        "windows": per_window,
        "aggregate": aggregate,
        "oos_degradation": degradation,
    }
