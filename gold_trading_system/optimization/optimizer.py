"""Parameter search with a robustness-first scoring function.

The score deliberately does **not** reward raw profit (which favours
overfit, high-risk parameter sets).  It rewards profit factor and
per-trade expectancy relative to the average loss, penalises drawdown
and small trade counts:

    pf_term        = 2 * log(min(profit_factor, 4))      # pf<=1 -> <= 0
    expectancy_ratio = clip(expectancy / |avg_loss|, -1, 1)
                       (falls back to sign(expectancy) if avg_loss is 0)
    trade_factor   = sqrt(min(total_trades, 100) / 100)  # <100 trades penalised
    dd_penalty     = 2 * max_drawdown_pct / 100          # pct in points
    low_count      = 0.5 if total_trades < 30 else 0
    score = (pf_term + expectancy_ratio) * trade_factor - dd_penalty - low_count

No trades (or a missing/undefined profit factor with no wins) scores
``-1e9`` -- a very low finite number so results stay JSON-serialisable
and sortable.  A profit factor of ``None`` *with* winning trades and
zero losses is treated as the cap (4.0) but still suffers the
low-trade-count penalty, so a handful of lucky trades cannot win.
"""
from __future__ import annotations

import itertools
import math
import random
from typing import Any, Callable

NO_SCORE = -1e9


def robust_score(summary: dict) -> float:
    """Robustness score for a metrics summary dict (higher is better)."""
    if not summary:
        return NO_SCORE
    trades = int(summary.get("total_trades") or 0)
    if trades <= 0:
        return NO_SCORE
    profit_factor = summary.get("profit_factor")
    if profit_factor is None:
        # None means "no losing trades" in compute_metrics.
        if int(summary.get("winning") or 0) > 0 and int(summary.get("losing") or 0) == 0:
            profit_factor = 4.0
        else:
            return NO_SCORE
    profit_factor = float(profit_factor)
    if not math.isfinite(profit_factor):
        profit_factor = 4.0
    expectancy = float(summary.get("expectancy") or 0.0)
    avg_loss = abs(float(summary.get("avg_loss") or 0.0))
    if avg_loss > 0:
        expectancy_ratio = max(-1.0, min(1.0, expectancy / avg_loss))
    else:
        expectancy_ratio = 1.0 if expectancy > 0 else (-1.0 if expectancy < 0 else 0.0)
    pf_term = 2.0 * math.log(max(min(profit_factor, 4.0), 1e-9))
    trade_factor = math.sqrt(min(trades, 100) / 100.0)
    drawdown_pct = float(summary.get("max_drawdown_pct") or 0.0)
    dd_penalty = 2.0 * max(drawdown_pct, 0.0) / 100.0
    low_count_penalty = 0.5 if trades < 30 else 0.0
    return float((pf_term + expectancy_ratio) * trade_factor - dd_penalty - low_count_penalty)


def _evaluate(params: dict, evaluate_fn: Callable[[dict], dict]) -> dict:
    try:
        summary = evaluate_fn(dict(params)) or {}
        return {"params": dict(params), "summary": summary, "score": robust_score(summary)}
    except Exception as exc:  # a bad parameter set must not kill the search
        return {
            "params": dict(params),
            "summary": {},
            "score": NO_SCORE,
            "error": f"{type(exc).__name__}: {exc}",
        }


def grid_search(
    param_grid: dict[str, list],
    evaluate_fn: Callable[[dict], dict],
) -> list[dict]:
    """Exhaustive grid search; results sorted by score, best first.

    ``evaluate_fn(params)`` must return a metrics summary dict (as from
    ``compute_metrics``).  Each result is
    ``{"params": ..., "summary": ..., "score": ...}`` (plus ``"error"``
    if that combination raised).
    """
    if not param_grid:
        return [_evaluate({}, evaluate_fn)]
    keys = list(param_grid)
    results = [
        _evaluate(dict(zip(keys, combo)), evaluate_fn)
        for combo in itertools.product(*(list(param_grid[k]) for k in keys))
    ]
    return sorted(results, key=lambda r: r["score"], reverse=True)


def _sample_value(spec: Any, rng: random.Random) -> Any:
    # list -> discrete choices; (low, high) numeric tuple -> uniform float;
    # (low, high, "int") -> uniform int; other tuples -> choices;
    # {"low":..,"high":..,"type":"int"|"float"} / {"choices":[...]} dicts.
    if isinstance(spec, list):
        return rng.choice(spec)
    if isinstance(spec, dict):
        if "choices" in spec:
            return rng.choice(list(spec["choices"]))
        low, high = float(spec["low"]), float(spec["high"])
        if spec.get("type") == "int":
            return rng.randint(int(low), int(high))
        return rng.uniform(low, high)
    if isinstance(spec, tuple):
        if len(spec) == 3 and spec[2] == "int":
            return rng.randint(int(spec[0]), int(spec[1]))
        if len(spec) == 2 and all(isinstance(v, (int, float)) for v in spec):
            return rng.uniform(float(spec[0]), float(spec[1]))
        return rng.choice(list(spec))
    return spec


def random_search(
    param_space: dict[str, Any],
    evaluate_fn: Callable[[dict], dict],
    n_iter: int = 20,
    seed: int = 42,
) -> list[dict]:
    """Random search over ``param_space``; results sorted best first.

    Space entries: ``(low, high)`` for a uniform float, ``(low, high,
    "int")`` for an int, a list for discrete choices.  Deterministic
    for a given ``seed``.
    """
    rng = random.Random(seed)
    results = []
    for _ in range(max(int(n_iter), 0)):
        params = {key: _sample_value(spec, rng) for key, spec in param_space.items()}
        results.append(_evaluate(params, evaluate_fn))
    return sorted(results, key=lambda r: r["score"], reverse=True)
