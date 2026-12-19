"""Honest model validation: overfit warnings and edge conclusions.

This module never claims a strategy is profitable.  The strongest
statement it will make is ``"possible edge - requires demo
validation"``; anything weaker is ``"no reliable edge"``.
"""
from __future__ import annotations

import statistics
from typing import Any, Optional

NO_EDGE = "no reliable edge"
POSSIBLE_EDGE = "possible edge - requires demo validation"


def _pf(summary: Optional[dict]) -> Optional[float]:
    if not summary:
        return None
    value = summary.get("profit_factor")
    return float(value) if value is not None else None


def overfit_warnings(
    in_sample_summary: Optional[dict],
    out_sample_summary: Optional[dict],
    param_results: Optional[list[dict]] = None,
) -> list[str]:
    """Return human-readable overfitting / reliability warnings.

    ``param_results`` is the list returned by ``grid_search`` /
    ``random_search`` (used to detect selection bias: the best of many
    tried parameter sets is expected to look good by chance alone).
    """
    warnings: list[str] = []
    in_sample = in_sample_summary or {}
    out_sample = out_sample_summary or {}

    oos_trades = int(out_sample.get("total_trades") or 0)
    if oos_trades == 0:
        warnings.append("No out-of-sample trades: the strategy is unvalidated.")
    elif oos_trades < 30:
        warnings.append(
            f"Only {oos_trades} out-of-sample trades (< 30): "
            "statistics are not reliable."
        )

    in_pf, oos_pf = _pf(in_sample), _pf(out_sample)
    if in_pf is not None and oos_pf is not None and in_pf > 0:
        drop = (in_pf - oos_pf) / in_pf
        if drop > 0.3:
            warnings.append(
                f"Profit factor degraded {drop:.0%} out of sample "
                f"({in_pf:.2f} -> {oos_pf:.2f}): likely overfitting."
            )
    if oos_pf is not None and oos_pf <= 1.0:
        warnings.append(
            f"Out-of-sample profit factor {oos_pf:.2f} <= 1.0: "
            "no edge after costs in unseen data."
        )

    in_exp = float(in_sample.get("expectancy") or 0.0)
    oos_exp = float(out_sample.get("expectancy") or 0.0)
    if in_exp > 0 and oos_exp <= 0:
        warnings.append(
            "Expectancy flipped from positive in-sample to "
            "non-positive out-of-sample."
        )
    elif in_exp > 0 and oos_exp < 0.5 * in_exp:
        warnings.append(
            "Out-of-sample expectancy is less than half the in-sample "
            "value: substantial degradation."
        )

    in_dd = float(in_sample.get("max_drawdown_pct") or 0.0)
    oos_dd = float(out_sample.get("max_drawdown_pct") or 0.0)
    if oos_dd > 30.0:
        warnings.append(
            f"Out-of-sample max drawdown {oos_dd:.1f}% is very large "
            "relative to the account."
        )
    if in_dd > 0 and oos_dd > 2.0 * in_dd:
        warnings.append(
            f"Out-of-sample drawdown ({oos_dd:.1f}%) is more than double "
            f"the in-sample drawdown ({in_dd:.1f}%)."
        )

    if param_results:
        tried = len(param_results)
        if tried > 50:
            warnings.append(
                f"{tried} parameter combinations were tried: the best "
                "result is subject to strong selection bias / multiple "
                "testing; demand out-of-sample confirmation."
            )
        scores = [
            float(r["score"]) for r in param_results
            if isinstance(r, dict) and r.get("score") is not None and float(r["score"]) > -1e8
        ]
        if len(scores) >= 5:
            best = max(scores)
            median = statistics.median(scores)
            spread = statistics.pstdev(scores) or 0.0
            if spread > 0 and best > median + 2.0 * spread:
                warnings.append(
                    "Best parameter score is an outlier versus the rest "
                    "of the search: likely a lucky spike, prefer a "
                    "parameter plateau over a peak."
                )
    return warnings


def edge_conclusion(oos_summary: Optional[dict]) -> str:
    """Honest one-line conclusion from out-of-sample metrics only.

    Returns ``"no reliable edge"`` unless *all* of these hold:
    at least 30 trades, profit factor > 1.1, positive expectancy,
    positive net profit, and max drawdown <= 40%.  Even then the
    conclusion is only ``"possible edge - requires demo validation"``
    -- backtests never prove profitability.
    """
    summary = oos_summary or {}
    trades = int(summary.get("total_trades") or 0)
    profit_factor = _pf(summary)
    expectancy = float(summary.get("expectancy") or 0.0)
    net_profit = float(summary.get("net_profit") or 0.0)
    drawdown_pct = float(summary.get("max_drawdown_pct") or 0.0)
    if (
        trades < 30
        or profit_factor is None
        or profit_factor <= 1.1
        or expectancy <= 0
        or net_profit <= 0
        or drawdown_pct > 40.0
    ):
        return NO_EDGE
    return POSSIBLE_EDGE
