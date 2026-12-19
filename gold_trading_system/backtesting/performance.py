"""Performance metrics for backtest trades and equity curves.

Conventions
-----------
* ``pnl`` in a trade dict is *net* P/L in account currency (after
  commission and swap).  ``gross_profit``/``gross_loss`` are derived from
  net per-trade P/L (gross_loss is reported as a positive magnitude).
* Percentages (``max_drawdown_pct``, ``return_pct``, ``win_rate``) are in
  percentage points: ``12.5`` means 12.5%, not 0.125.
* Undefined ratios are ``None`` (JSON-safe) rather than ``inf``/``nan``.
  In particular ``profit_factor`` is ``None`` when there are no losing
  trades (it would otherwise be infinite) *or* no trades at all, and
  ``recovery_factor`` is ``None`` when there was no drawdown.
* Sharpe/Sortino use daily equity returns when an equity curve with a
  ``time`` column is supplied (last equity per UTC calendar day,
  annualised with sqrt(252), risk-free rate 0).  Without a usable equity
  curve they fall back to the per-trade P/L series scaled by the initial
  balance, annualised by sqrt(trades) -- a rough, documented fallback.
  With fewer than 3 return observations or zero variance they are 0.0.
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Iterable, Optional, Sequence

import numpy as np
import pandas as pd


def max_drawdown(equity_series: Sequence[float] | pd.Series) -> tuple[float, float]:
    """Return ``(max_drawdown_money, max_drawdown_pct)`` for an equity series.

    Money is a positive magnitude; pct is percentage points relative to
    the running peak.  Empty/degenerate series give ``(0.0, 0.0)``.
    """
    values = [float(v) for v in equity_series if v is not None and np.isfinite(float(v))]
    if not values:
        return 0.0, 0.0
    peak = values[0]
    worst_money = 0.0
    worst_pct = 0.0
    for value in values:
        peak = max(peak, value)
        dd = peak - value
        if dd > worst_money:
            worst_money = dd
        if peak > 0:
            worst_pct = max(worst_pct, dd / peak * 100.0)
    return float(worst_money), float(worst_pct)


def _finite(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def _group_stats(trades: list[dict], key: str) -> dict[str, dict]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for trade in trades:
        groups[str(trade.get(key) or "unknown")].append(trade)
    out: dict[str, dict] = {}
    for name, rows in sorted(groups.items()):
        pnls = [_finite(r.get("pnl")) for r in rows]
        wins = [p for p in pnls if p > 0]
        losses = [p for p in pnls if p < 0]
        gross_profit = sum(wins)
        gross_loss = abs(sum(losses))
        out[name] = {
            "trades": len(rows),
            "winning": len(wins), "winning_trades": len(wins),
            "losing": len(losses), "losing_trades": len(losses),
            "win_rate": (len(wins) / len(rows) * 100.0) if rows else 0.0,
            "net_profit": float(sum(pnls)),
            "profit_factor": (gross_profit / gross_loss) if gross_loss > 0 else None,
            "expectancy": float(sum(pnls) / len(rows)) if rows else 0.0,
        }
    return out


def _equity_values(equity: Optional[pd.DataFrame], initial_balance: float) -> list[float]:
    if equity is None or len(equity) == 0:
        return []
    col = next((c for c in ("equity", "balance", "value") if c in equity.columns), None)
    if col is None:
        return []
    values = [_finite(v, float("nan")) for v in equity[col].tolist()]
    values = [v for v in values if math.isfinite(v)]
    # The starting balance is a legitimate peak for drawdown purposes.
    return [float(initial_balance)] + values


def _sharpe_sortino(
    trades: list[dict], equity: Optional[pd.DataFrame], initial_balance: float
) -> tuple[float, float]:
    returns: Optional[np.ndarray] = None
    annualiser = math.sqrt(252.0)
    if equity is not None and len(equity) >= 3 and "time" in equity.columns:
        col = next((c for c in ("equity", "balance", "value") if c in equity.columns), None)
        if col is not None:
            frame = equity[["time", col]].copy()
            frame["time"] = pd.to_datetime(frame["time"], utc=True, errors="coerce")
            frame = frame.dropna(subset=["time"]).sort_values("time")
            if len(frame) >= 3:
                daily = frame.set_index("time")[col].resample("1D").last().dropna()
                if len(daily) >= 4:
                    rets = daily.pct_change().dropna().to_numpy(dtype=float)
                    rets = rets[np.isfinite(rets)]
                    if len(rets) >= 3:
                        returns = rets
    if returns is None:
        # Fallback: per-trade returns on initial balance.
        if initial_balance > 0 and len(trades) >= 3:
            returns = np.array(
                [_finite(t.get("pnl")) / initial_balance for t in trades], dtype=float
            )
            annualiser = math.sqrt(len(trades))
        else:
            return 0.0, 0.0
    if len(returns) < 3:
        return 0.0, 0.0
    mean = float(np.mean(returns))
    std = float(np.std(returns, ddof=1)) if len(returns) > 1 else 0.0
    downside = returns[returns < 0]
    downside_dev = float(np.sqrt(np.mean(downside**2))) if len(downside) else 0.0
    sharpe = (mean / std * annualiser) if std > 0 else 0.0
    sortino = (mean / downside_dev * annualiser) if downside_dev > 0 else 0.0
    return float(sharpe), float(sortino)


def _max_streak(pnls: Iterable[float], positive: bool) -> int:
    best = current = 0
    for pnl in pnls:
        hit = pnl > 0 if positive else pnl < 0
        current = current + 1 if hit else 0
        best = max(best, current)
    return best


def compute_metrics(
    trades: list[dict],
    equity: Optional[pd.DataFrame] = None,
    initial_balance: float = 1000.0,
) -> dict:
    """Compute the full summary dict for a list of trade dicts.

    Safe with zero trades: counts are 0, money figures 0.0, undefined
    ratios ``None``, ``final_balance`` equals ``initial_balance``.
    """
    trades = list(trades or [])
    initial_balance = float(initial_balance)
    pnls = [_finite(t.get("pnl")) for t in trades]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p < 0]
    total = len(trades)
    gross_profit = float(sum(wins))
    gross_loss = float(abs(sum(losses)))
    net_profit = float(sum(pnls))

    equity_values = _equity_values(equity, initial_balance)
    if equity_values:
        dd_money, dd_pct = max_drawdown(equity_values)
        final_balance = float(equity_values[-1])
    else:
        # No equity curve: build one from cumulative trade P/L.
        running = [initial_balance]
        for pnl in pnls:
            running.append(running[-1] + pnl)
        dd_money, dd_pct = max_drawdown(running)
        final_balance = float(initial_balance + net_profit)

    sharpe, sortino = _sharpe_sortino(trades, equity, initial_balance)

    rr_values = [_finite(t.get("rr"), float("nan")) for t in trades]
    rr_values = [r for r in rr_values if math.isfinite(r)]
    mae_values = [_finite(t.get("mae"), float("nan")) for t in trades]
    mae_values = [v for v in mae_values if math.isfinite(v)]
    mfe_values = [_finite(t.get("mfe"), float("nan")) for t in trades]
    mfe_values = [v for v in mfe_values if math.isfinite(v)]

    # Trades per calendar day, inclusive of first entry and last exit day.
    trades_per_day = 0.0
    if total:
        times = []
        for trade in trades:
            for key in ("entry_time", "exit_time"):
                stamp = pd.to_datetime(trade.get(key), utc=True, errors="coerce")
                if pd.notna(stamp):
                    times.append(stamp)
        if times:
            span_days = (max(times).date() - min(times).date()).days + 1
            trades_per_day = total / max(span_days, 1)
        else:
            trades_per_day = float(total)

    return {
        "total_trades": total,
        "winning": len(wins), "winning_trades": len(wins),
        "losing": len(losses), "losing_trades": len(losses),
        "win_rate": (len(wins) / total * 100.0) if total else 0.0,
        "gross_profit": gross_profit,
        "gross_loss": gross_loss,
        "net_profit": net_profit,
        # None when undefined (no losses -> infinite; no trades -> 0/0).
        "profit_factor": (gross_profit / gross_loss) if gross_loss > 0 else None,
        "expectancy": (net_profit / total) if total else 0.0,
        "avg_win": float(np.mean(wins)) if wins else 0.0,
        "avg_loss": float(np.mean(losses)) if losses else 0.0,
        "max_drawdown_money": float(dd_money),
        "max_drawdown_pct": float(dd_pct),
        "recovery_factor": (net_profit / dd_money) if dd_money > 0 else None,
        "sharpe": sharpe,
        "sortino": sortino,
        "avg_rr": float(np.mean(rr_values)) if rr_values else 0.0,
        "consecutive_wins_max": _max_streak(pnls, positive=True),
        "consecutive_losses_max": _max_streak(pnls, positive=False),
        "trades_per_day": float(trades_per_day),
        "by_session": _group_stats(trades, "session"),
        "by_regime": _group_stats(trades, "regime"),
        "avg_mae": float(np.mean(mae_values)) if mae_values else 0.0,
        "avg_mfe": float(np.mean(mfe_values)) if mfe_values else 0.0,
        "initial_balance": initial_balance,
        "final_balance": final_balance,
        "return_pct": (
            (final_balance - initial_balance) / initial_balance * 100.0
            if initial_balance
            else 0.0
        ),
    }
