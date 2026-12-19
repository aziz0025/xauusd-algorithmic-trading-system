"""Session classification and descriptive statistics.

Sessions are determined from **local** clock hours in ``Europe/London`` and
``America/New_York`` via :mod:`zoneinfo`, so daylight-saving transitions in
both zones (which occur on different dates) are handled correctly:

* ``london_new_york_overlap`` — London 08:00-17:00 and New York 08:00-17:00
  local time simultaneously (typically the most liquid gold hours).
* ``london`` — London hours only.
* ``new_york`` — New York hours only.
* ``asian`` — before the London open (London local hour < 08:00), covering
  the Tokyo/Sydney session as seen from London.
* ``off_hours`` — after the New York close / late evening.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Iterable, Mapping
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

LONDON = ZoneInfo("Europe/London")
NEW_YORK = ZoneInfo("America/New_York")

SESSIONS: tuple[str, ...] = (
    "asian", "london", "new_york", "london_new_york_overlap", "off_hours",
)

_SESSION_START = 8
_SESSION_END = 17


def session_of(ts: Any) -> str:
    """Return the trading session for a timestamp.

    ``ts`` may be a timezone-aware or naive ``datetime``/``pandas.Timestamp``
    or an ISO string; naive values are assumed to be UTC.
    """
    stamp = pd.Timestamp(ts)
    if pd.isna(stamp):
        return "off_hours"
    if stamp.tzinfo is None:
        stamp = stamp.tz_localize("UTC")
    moment: datetime = stamp.to_pydatetime().astimezone(timezone.utc)
    london_hour = moment.astimezone(LONDON).hour
    new_york_hour = moment.astimezone(NEW_YORK).hour
    london_open = _SESSION_START <= london_hour < _SESSION_END
    new_york_open = _SESSION_START <= new_york_hour < _SESSION_END
    if london_open and new_york_open:
        return "london_new_york_overlap"
    if london_open:
        return "london"
    if new_york_open:
        return "new_york"
    if london_hour < _SESSION_START:
        return "asian"
    return "off_hours"


def add_sessions(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``df`` with a ``session`` column (from ``time``)."""
    out = df.copy()
    times = pd.to_datetime(out["time"], utc=True, errors="coerce")
    out["session"] = [session_of(t) if pd.notna(t) else "off_hours" for t in times]
    return out


def _trade_excursions(trade: Mapping[str, Any]) -> tuple[float, float, float | None] | None:
    """Extract (mae, mfe, realised) in price units from one trade dict.

    MAE is returned as a negative (or zero) number, MFE as positive.
    Accepts either precomputed ``mae``/``mfe`` values (either sign
    convention) or ``entry``/``direction`` plus the extreme prices reached
    during the trade under any of ``high``/``highest_high``/``max_high``
    and ``low``/``lowest_low``/``min_low``.
    """
    realised: float | None = None
    entry = trade.get("entry", trade.get("entry_price"))
    exit_price = trade.get("exit", trade.get("exit_price"))
    direction = str(trade.get("direction", "BUY")).upper()
    sign = 1.0 if direction == "BUY" else -1.0
    if entry is not None and exit_price is not None:
        realised = sign * (float(exit_price) - float(entry))
    if trade.get("mae") is not None and trade.get("mfe") is not None:
        return -abs(float(trade["mae"])), abs(float(trade["mfe"])), realised
    high = next((trade[k] for k in ("highest_high", "max_high", "high")
                 if trade.get(k) is not None), None)
    low = next((trade[k] for k in ("lowest_low", "min_low", "low")
                if trade.get(k) is not None), None)
    if entry is None or high is None or low is None:
        return None
    entry_f, high_f, low_f = float(entry), float(high), float(low)
    if direction == "BUY":
        mfe, mae = high_f - entry_f, low_f - entry_f
    else:
        mfe, mae = entry_f - low_f, entry_f - high_f
    return min(mae, 0.0), max(mfe, 0.0), realised


def mae_mfe(trades: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate maximum adverse/favourable excursion over ``trades``.

    Each trade is a dict as described in :func:`_trade_excursions`.  Values
    are in price units; divide by the initial risk distance beforehand if
    R-multiples are wanted.  Returns counts and mean/median/worst MAE,
    mean/median/best MFE, the mean MFE/|MAE| ratio, and mean capture
    efficiency (realised / MFE) when exit prices are available.
    """
    excursions = [e for e in (_trade_excursions(t) for t in trades) if e is not None]
    if not excursions:
        return {
            "count": 0, "mean_mae": 0.0, "median_mae": 0.0, "worst_mae": 0.0,
            "mean_mfe": 0.0, "median_mfe": 0.0, "best_mfe": 0.0,
            "mean_mfe_mae_ratio": 0.0, "mean_capture_efficiency": None,
        }
    maes = np.array([e[0] for e in excursions], dtype=float)
    mfes = np.array([e[1] for e in excursions], dtype=float)
    ratios = mfes / np.maximum(np.abs(maes), 1e-12)
    captures = [e[2] / e[1] for e in excursions if e[2] is not None and e[1] > 0]
    return {
        "count": int(len(excursions)),
        "mean_mae": float(maes.mean()),
        "median_mae": float(np.median(maes)),
        "worst_mae": float(maes.min()),
        "mean_mfe": float(mfes.mean()),
        "median_mfe": float(np.median(mfes)),
        "best_mfe": float(mfes.max()),
        "mean_mfe_mae_ratio": float(ratios.mean()),
        "mean_capture_efficiency": float(np.mean(captures)) if captures else None,
    }


def statistical_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Descriptive statistics for a candle frame (JSON-serialisable).

    Includes bar count, time range, close-to-close return statistics
    (per-bar, not annualised, since the timeframe is not assumed), maximum
    drawdown of the close series, up-bar fraction, mean spread when
    available, and per-session bar counts / mean returns / return stdev.
    """
    if df is None or len(df) == 0:
        return {"rows": 0, "start": None, "end": None, "sessions": {}}
    close = pd.to_numeric(df["close"], errors="coerce")
    returns = close.pct_change().dropna()
    equity = close / close.dropna().iloc[0] if close.notna().any() else close
    drawdown = equity / equity.cummax() - 1.0
    times = pd.to_datetime(df["time"], utc=True, errors="coerce") if "time" in df else None

    sessions: dict[str, Any] = {}
    if times is not None:
        frame = pd.DataFrame(
            {"session": [session_of(t) if pd.notna(t) else "off_hours" for t in times],
             "return": close.pct_change()}
        )
        for name, group in frame.groupby("session"):
            group_returns = group["return"].dropna()
            sessions[str(name)] = {
                "bars": int(len(group)),
                "mean_return": float(group_returns.mean()) if len(group_returns) else 0.0,
                "stdev_return": float(group_returns.std()) if len(group_returns) > 1 else 0.0,
            }

    summary: dict[str, Any] = {
        "rows": int(len(df)),
        "start": times.min().isoformat() if times is not None and times.notna().any() else None,
        "end": times.max().isoformat() if times is not None and times.notna().any() else None,
        "first_close": float(close.dropna().iloc[0]) if close.notna().any() else None,
        "last_close": float(close.dropna().iloc[-1]) if close.notna().any() else None,
        "total_return": float(close.dropna().iloc[-1] / close.dropna().iloc[0] - 1.0)
        if close.notna().sum() > 1 else 0.0,
        "mean_return": float(returns.mean()) if len(returns) else 0.0,
        "stdev_return": float(returns.std()) if len(returns) > 1 else 0.0,
        "sharpe_per_bar": float(returns.mean() / returns.std())
        if len(returns) > 1 and returns.std() > 0 else 0.0,
        "best_return": float(returns.max()) if len(returns) else 0.0,
        "worst_return": float(returns.min()) if len(returns) else 0.0,
        "up_bar_fraction": float((returns > 0).mean()) if len(returns) else 0.0,
        "max_drawdown": float(drawdown.min()) if drawdown.notna().any() else 0.0,
        "sessions": sessions,
    }
    if "spread" in df.columns:
        spread = pd.to_numeric(df["spread"], errors="coerce")
        summary["spread_mean"] = float(spread.mean()) if spread.notna().any() else None
        summary["spread_max"] = float(spread.max()) if spread.notna().any() else None
    return summary


__all__ = [
    "SESSIONS",
    "add_sessions",
    "mae_mfe",
    "session_of",
    "statistical_summary",
]
