"""Smart Money Concepts (SMC) market-structure primitives.

Conventions (apply to every function in this module)
----------------------------------------------------
* Input ``df`` is a candle DataFrame with columns
  ``time`` (UTC), ``open``, ``high``, ``low``, ``close``, ``tick_volume``,
  ordered oldest -> newest.  All candles are *closed* candles.
* NO LOOK-AHEAD: a function evaluating the frame may only use rows up to the
  last row supplied, and a swing at positional index ``i`` is only *confirmed*
  once ``strength`` further closed candles exist after it
  (``i + strength <= len(df) - 1``).  Unconfirmed swings near the right edge
  are never returned, so calling these functions on ``df.iloc[:k]`` gives
  exactly the information that was knowable at candle ``k - 1``.
* ``index`` fields are positional (0-based) row numbers in the frame as
  supplied, not DataFrame index labels.
* Direction strings are ``'BUY'`` / ``'SELL'`` (see ``gold_trading_system.core``).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from ..core import BUY, SELL

__all__ = [
    "Swing", "StructureEvent", "LiquidityPool", "Sweep", "Zone",
    "find_swings", "market_bias", "structure_events", "liquidity_pools",
    "find_sweeps", "find_fvgs", "find_order_blocks", "premium_discount",
    "support_resistance", "displacement",
]


@dataclass(frozen=True)
class Swing:
    """A confirmed swing point.

    Swing high at ``i``: ``high[i]`` is the maximum high of the window
    ``[i-strength, i+strength]`` and is its first occurrence (so a plateau of
    equal highs yields one swing, at its first candle).  Swing low is the
    mirror image with minima.  ``kind`` is ``'high'`` or ``'low'``.
    """
    index: int
    time: Any
    price: float
    kind: str  # 'high' | 'low'


@dataclass(frozen=True)
class StructureEvent:
    """A close through a confirmed swing level.

    ``kind`` is ``'BOS'`` (break of structure: break in the same direction as
    the previous break, or the first break) or ``'CHOCH'`` (change of
    character: break opposite to the previous break).  ``direction`` is
    ``'BUY'`` for a close above a swing high, ``'SELL'`` for a close below a
    swing low.  ``level`` is the swing price that was broken, ``index`` /
    ``time`` identify the breaking (closed) candle.
    """
    index: int
    time: Any
    kind: str  # 'BOS' | 'CHOCH'
    direction: str  # BUY | SELL
    level: float


@dataclass(frozen=True)
class LiquidityPool:
    """A price level where stop orders are assumed to rest.

    ``kind='buy_side'``: above swing/equal highs (buy stops of shorts).
    ``kind='sell_side'``: below swing/equal lows (sell stops of longs).
    ``source`` describes the origin, e.g. ``'swing_high'`` or
    ``'equal_highs x3'``.  ``index`` is the positional candle index at which
    the pool became knowable (last contributing swing index + strength);
    ``-1`` means "available from the start" for manually built pools.  It is
    used by :func:`find_sweeps` to avoid look-ahead.
    """
    price: float
    kind: str  # 'buy_side' | 'sell_side'
    source: str
    index: int = -1
    time: Any = None


@dataclass(frozen=True)
class Sweep:
    """A liquidity grab: price pierces a pool intra-candle but closes back.

    Buy-side pool swept: ``high > pool_price`` and ``close < pool_price``
    (direction ``'SELL'`` — the anticipated reversal).  Sell-side pool swept:
    ``low < pool_price`` and ``close > pool_price`` (direction ``'BUY'``).
    """
    index: int
    time: Any
    direction: str  # BUY | SELL (reversal direction after the sweep)
    pool_price: float


@dataclass(frozen=True)
class Zone:
    """A price zone: ``kind`` is ``'order_block'`` or ``'fvg'``.

    ``direction`` is the trade direction the zone supports (``'BUY'`` zones
    are demand / bullish imbalance below price, ``'SELL'`` zones supply /
    bearish imbalance above price).  Always ``top >= bottom``.
    """
    kind: str  # 'order_block' | 'fvg'
    direction: str  # BUY | SELL
    top: float
    bottom: float
    index: int
    time: Any


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    """Return a positionally-indexed copy with float OHLC columns."""
    if df is None or len(df) == 0:
        return pd.DataFrame(columns=["time", "open", "high", "low", "close"])
    # Fast path (hot loop in backtests): already-clean positional frame.
    try:
        if (isinstance(df.index, pd.RangeIndex) and df.index.start == 0
                and df.index.step == 1
                and all(df[c].dtype.kind == "f" for c in ("open", "high", "low", "close"))
                and not bool(df["close"].isna().any())):
            return df
    except (KeyError, TypeError, ValueError):
        pass
    out = df.reset_index(drop=True).copy()
    for col in ("open", "high", "low", "close"):
        out[col] = pd.to_numeric(out[col], errors="coerce")
    return out.dropna(subset=["open", "high", "low", "close"]).reset_index(drop=True)


def _time_at(df: pd.DataFrame, i: int) -> Any:
    return df["time"].iloc[i] if "time" in df.columns else i


def find_swings(df: pd.DataFrame, strength: int = 2) -> list[Swing]:
    """Confirmed swing highs/lows (see :class:`Swing` for the exact math).

    Only indices ``strength <= i <= len(df)-1-strength`` can be swings, which
    is precisely the confirmation rule: the ``strength`` candles after ``i``
    must already be closed.  Result is ordered by index.
    """
    d = _clean(df)
    n = len(d)
    if strength < 1:
        raise ValueError("strength must be >= 1")
    if n < 2 * strength + 1:
        return []
    highs = d["high"].to_numpy(dtype=float)
    lows = d["low"].to_numpy(dtype=float)
    times = d["time"].tolist() if "time" in d.columns else list(range(n))
    # Vectorised equivalent of the window definition: centre must be the
    # first occurrence of the window extreme (strictly greater than earlier
    # candles in the window, greater-or-equal to later ones).
    import numpy as _np
    centre_h = highs[strength:n - strength]
    centre_l = lows[strength:n - strength]
    is_high = _np.ones(len(centre_h), dtype=bool)
    is_low = _np.ones(len(centre_l), dtype=bool)
    for offset in range(1, strength + 1):
        is_high &= centre_h > highs[strength - offset:n - strength - offset]
        is_high &= centre_h >= highs[strength + offset:n - strength + offset]
        is_low &= centre_l < lows[strength - offset:n - strength - offset]
        is_low &= centre_l <= lows[strength + offset:n - strength + offset]
    swings: list[Swing] = []
    for pos in _np.flatnonzero(is_high | is_low):
        i = int(pos) + strength
        if is_high[pos]:
            swings.append(Swing(i, times[i], float(highs[i]), "high"))
        if is_low[pos]:
            swings.append(Swing(i, times[i], float(lows[i]), "low"))
    return swings


def market_bias(df: pd.DataFrame, strength: int = 2) -> int:
    """Directional bias from the last two confirmed swing highs and lows.

    ``+1`` (bullish) iff last swing high > previous swing high (HH) *and*
    last swing low > previous swing low (HL).  ``-1`` (bearish) iff LH and
    LL.  Anything else (mixed structure, equal swings, or fewer than two
    confirmed swings of either kind) returns ``0`` — no tradeable bias.
    """
    swings = find_swings(df, strength)
    highs = [s.price for s in swings if s.kind == "high"]
    lows = [s.price for s in swings if s.kind == "low"]
    if len(highs) < 2 or len(lows) < 2:
        return 0
    if highs[-1] > highs[-2] and lows[-1] > lows[-2]:
        return 1
    if highs[-1] < highs[-2] and lows[-1] < lows[-2]:
        return -1
    return 0


def structure_events(df: pd.DataFrame, strength: int = 2) -> list[StructureEvent]:
    """BOS/CHOCH events from closes through confirmed swing levels.

    Walk candles oldest -> newest.  A swing becomes an active level once it
    is confirmed (candle ``swing.index + strength`` has closed); the active
    high level is the most recent confirmed swing high, likewise for lows.
    When a candle *closes* above the active high level, a BUY event fires at
    that candle and the level is consumed (cleared until a new swing high
    confirms); closes below the active low level mirror this.  The event is
    a CHOCH if its direction opposes the previous event's direction, else a
    BOS.  Wick-only pierces do not count (those are sweeps, see
    :func:`find_sweeps`).
    """
    d = _clean(df)
    n = len(d)
    if n == 0:
        return []
    swings = find_swings(d, strength)
    closes = d["close"].to_numpy(dtype=float)
    events: list[StructureEvent] = []
    active_high: Swing | None = None
    active_low: Swing | None = None
    last_direction: str | None = None
    ptr = 0
    for i in range(n):
        # Activate every swing confirmed by the close of candle i.
        while ptr < len(swings) and swings[ptr].index + strength <= i:
            s = swings[ptr]
            if s.kind == "high":
                active_high = s
            else:
                active_low = s
            ptr += 1
        if active_high is not None and closes[i] > active_high.price:
            kind = "CHOCH" if last_direction == SELL else "BOS"
            events.append(StructureEvent(i, _time_at(d, i), kind, BUY, active_high.price))
            last_direction = BUY
            active_high = None
        elif active_low is not None and closes[i] < active_low.price:
            kind = "CHOCH" if last_direction == BUY else "BOS"
            events.append(StructureEvent(i, _time_at(d, i), kind, SELL, active_low.price))
            last_direction = SELL
            active_low = None
    return events


def liquidity_pools(df: pd.DataFrame, strength: int = 2,
                    tolerance: float = 0.10) -> list[LiquidityPool]:
    """Liquidity pools at swing highs/lows, clustering near-equal levels.

    ``tolerance`` is in *price units* (e.g. ``0.10`` = 10 points on XAUUSD
    with point=0.01).  Swing highs sorted by price are greedily clustered:
    a swing joins the current cluster while ``price - cluster_min <=
    tolerance``.  A cluster of >= 2 becomes one ``'equal_highs xN'`` pool at
    the cluster mean price; a lone swing becomes a ``'swing_high'`` pool.
    Swing lows mirror this as sell-side pools.  Pools are returned sorted
    by price.  ``pool.index`` is when the pool became knowable (last swing
    index + strength), enabling look-ahead-free sweep detection.
    """
    if tolerance < 0:
        raise ValueError("tolerance must be >= 0")
    swings = find_swings(df, strength)
    pools: list[LiquidityPool] = []
    for swing_kind, pool_kind, label in (
            ("high", "buy_side", "high"), ("low", "sell_side", "low")):
        group = sorted((s for s in swings if s.kind == swing_kind),
                       key=lambda s: s.price)
        clusters: list[list[Swing]] = []
        for s in group:
            if clusters and s.price - clusters[-1][0].price <= tolerance:
                clusters[-1].append(s)
            else:
                clusters.append([s])
        for cluster in clusters:
            price = sum(s.price for s in cluster) / len(cluster)
            last = max(cluster, key=lambda s: s.index)
            source = (f"equal_{label}s x{len(cluster)}" if len(cluster) >= 2
                      else f"swing_{label}")
            pools.append(LiquidityPool(price=float(price), kind=pool_kind,
                                       source=source,
                                       index=last.index + strength,
                                       time=last.time))
    return sorted(pools, key=lambda p: p.price)


def find_sweeps(df: pd.DataFrame, pools: list[LiquidityPool]) -> list[Sweep]:
    """First sweep of each pool (see :class:`Sweep` for the exact math).

    A pool can only be swept by candles strictly after it became knowable
    (``candle_index > pool.index``; manually built pools with ``index=-1``
    are available from candle 0).  Each pool is reported at most once — the
    first time it is swept, its resting liquidity is assumed taken.
    Results are ordered by candle index.
    """
    d = _clean(df)
    if len(d) == 0 or not pools:
        return []
    highs = d["high"].to_numpy(dtype=float)
    lows = d["low"].to_numpy(dtype=float)
    times = d["time"].tolist() if "time" in d.columns else list(range(n))
    closes = d["close"].to_numpy(dtype=float)
    sweeps: list[Sweep] = []
    for pool in pools:
        start = max(0, pool.index + 1)
        for i in range(start, len(d)):
            if pool.kind == "buy_side" and highs[i] > pool.price > closes[i]:
                sweeps.append(Sweep(i, _time_at(d, i), SELL, pool.price))
                break
            if pool.kind == "sell_side" and lows[i] < pool.price < closes[i]:
                sweeps.append(Sweep(i, _time_at(d, i), BUY, pool.price))
                break
    return sorted(sweeps, key=lambda s: s.index)


def find_fvgs(df: pd.DataFrame) -> list[Zone]:
    """Fair Value Gaps (3-candle imbalances).

    Bullish FVG confirmed at candle ``i`` iff ``low[i] > high[i-2]``; the
    zone is ``[bottom=high[i-2], top=low[i]]``, direction BUY, and the
    middle candle ``i-1`` is the displacement leg.  Bearish FVG iff
    ``high[i] < low[i-2]``; zone ``[bottom=high[i], top=low[i-2]]``,
    direction SELL.  ``index``/``time`` identify candle ``i`` — the first
    candle at which the gap is knowable.
    """
    d = _clean(df)
    zones: list[Zone] = []
    highs = d["high"].to_numpy(dtype=float)
    lows = d["low"].to_numpy(dtype=float)
    times = d["time"].tolist() if "time" in d.columns else list(range(n))
    for i in range(2, len(d)):
        if lows[i] > highs[i - 2]:
            zones.append(Zone("fvg", BUY, float(lows[i]), float(highs[i - 2]),
                              i, _time_at(d, i)))
        elif highs[i] < lows[i - 2]:
            zones.append(Zone("fvg", SELL, float(lows[i - 2]), float(highs[i]),
                              i, _time_at(d, i)))
    return zones


def find_order_blocks(df: pd.DataFrame, strength: int = 2,
                      lookback: int = 10) -> list[Zone]:
    """Order blocks: last opposite candle before a structure-breaking move.

    For every structure event (BOS/CHOCH) at candle ``e`` with direction
    BUY, scan backwards from ``e-1`` up to ``lookback`` candles and take the
    first bearish candle (``close < open``) found — the last down-candle
    before the displacement that broke structure.  Its full range
    ``[low, high]`` is a BUY (demand) order block.  SELL events mirror this
    with the last bullish candle.  Duplicate zones (same candle and
    direction, e.g. from two events) are returned once.
    """
    d = _clean(df)
    if len(d) == 0:
        return []
    opens = d["open"].to_numpy(dtype=float)
    closes = d["close"].to_numpy(dtype=float)
    highs = d["high"].to_numpy(dtype=float)
    lows = d["low"].to_numpy(dtype=float)
    times = d["time"].tolist() if "time" in d.columns else list(range(n))
    zones: list[Zone] = []
    seen: set[tuple[int, str]] = set()
    for event in structure_events(d, strength):
        for j in range(event.index - 1, max(-1, event.index - 1 - lookback), -1):
            opposite = (closes[j] < opens[j]) if event.direction == BUY \
                else (closes[j] > opens[j])
            if opposite:
                if (j, event.direction) not in seen:
                    seen.add((j, event.direction))
                    zones.append(Zone("order_block", event.direction,
                                      float(highs[j]), float(lows[j]),
                                      j, _time_at(d, j)))
                break
    return sorted(zones, key=lambda z: z.index)


def premium_discount(df: pd.DataFrame, strength: int = 2) -> dict:
    """Where the last close sits inside the current swing range.

    ``range_high`` / ``range_low`` are the most recent confirmed swing high
    and swing low (falling back to the frame's extreme high/low if no
    confirmed swing of that kind exists yet).  ``midpoint = (range_high +
    range_low) / 2``.  ``zone`` is ``'premium'`` if last close > midpoint,
    ``'discount'`` if below, ``'equilibrium'`` if exactly at it.
    ``position`` is ``(close - range_low) / (range_high - range_low)``
    clamped to [0, 1] (0 = range low, 1 = range high; 0.5 for a degenerate
    range; price beyond the last confirmed swing clamps to the edge).
    SMC convention: look for BUY setups in discount, SELL setups in premium.
    """
    d = _clean(df)
    if len(d) == 0:
        return {"range_high": None, "range_low": None, "midpoint": None,
                "zone": "equilibrium", "position": 0.5}
    swings = find_swings(d, strength)
    swing_highs = [s.price for s in swings if s.kind == "high"]
    swing_lows = [s.price for s in swings if s.kind == "low"]
    range_high = swing_highs[-1] if swing_highs else float(d["high"].max())
    range_low = swing_lows[-1] if swing_lows else float(d["low"].min())
    if range_high < range_low:  # stale swings can cross in a fast move
        range_high, range_low = max(range_high, range_low), min(range_high, range_low)
    midpoint = (range_high + range_low) / 2.0
    close = float(d["close"].iloc[-1])
    zone = "premium" if close > midpoint else "discount" if close < midpoint \
        else "equilibrium"
    span = range_high - range_low
    position = max(0.0, min(1.0, (close - range_low) / span)) if span > 0 else 0.5
    return {"range_high": float(range_high), "range_low": float(range_low),
            "midpoint": float(midpoint), "zone": zone,
            "position": float(position)}


def support_resistance(df: pd.DataFrame, strength: int = 2,
                       max_levels: int = 5) -> dict:
    """Nearest confirmed swing levels around the last close.

    ``support``: confirmed swing-low prices strictly below the last close,
    nearest first (descending).  ``resistance``: confirmed swing-high prices
    strictly above the last close, nearest first (ascending).  Exact
    duplicate prices are collapsed; each list is capped at ``max_levels``.
    """
    d = _clean(df)
    if len(d) == 0:
        return {"support": [], "resistance": []}
    close = float(d["close"].iloc[-1])
    swings = find_swings(d, strength)
    support = sorted({s.price for s in swings
                      if s.kind == "low" and s.price < close}, reverse=True)
    resistance = sorted({s.price for s in swings
                         if s.kind == "high" and s.price > close})
    return {"support": [float(p) for p in support[:max_levels]],
            "resistance": [float(p) for p in resistance[:max_levels]]}


def displacement(df: pd.DataFrame, index: int, atr_value: float) -> bool:
    """True if candle ``index`` is a displacement (impulsive) candle.

    Definition: body ``|close-open| >= 0.8 * atr_value`` *and* body is at
    least 60% of the candle range ``high-low`` (a decisive close near one
    extreme, not a long-wicked indecision candle).  Returns False for an
    out-of-range index or a non-positive/NaN ATR.
    """
    d = _clean(df)
    if atr_value is None or not (atr_value > 0) or not (0 <= index < len(d)):
        return False
    row = d.iloc[index]
    body = abs(float(row["close"]) - float(row["open"]))
    candle_range = float(row["high"]) - float(row["low"])
    if candle_range <= 0:
        return False
    return body >= 0.8 * float(atr_value) and body / candle_range >= 0.6
