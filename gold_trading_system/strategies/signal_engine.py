"""Multi-timeframe SMC signal engine (M15 bias / M5 setup / M1 trigger).

All inputs are closed-candle DataFrames (``time, open, high, low, close,
tick_volume``); evaluation uses only the last row of each frame and history
before it — no look-ahead.

Decision outline
----------------
1. M15 market bias (HH/HL or LH/LL of confirmed swings) must be non-zero;
   it fixes the only allowed direction.
2. M5 confirmations, each counted at most once: aligned structure event
   (BOS/CHOCH) in the last 20 candles, aligned liquidity sweep in the last
   20, aligned displacement candle in the last 5, and a reaction at an
   aligned order block / FVG by the last M5 candle.
3. M1 trigger (required): wick rejection on the last candle, or an aligned
   M1 structure break in the last 3 candles.
4. Gates: spread <= ``cfg.max_spread_points``; M1 ATR within a volatility
   band (0.5x-2.5x its own 50-candle median ATR); at least 3 confirmations
   in total; quality >= ``cfg.min_signal_quality``; RR >= ``cfg.min_rr``.

Quality is a weighted confirmation score (structure 0.25, zone reaction
0.20, M1 trigger 0.20, sweep 0.20, displacement 0.15) plus small bonuses
for premium/discount alignment (+0.05) and spread headroom (up to +0.05),
capped at 1.0.  Three strong confirmations can therefore pass the default
0.60 gate while three weak ones cannot.
"""
from __future__ import annotations

import math
from typing import Any

import pandas as pd

from ..core import BUY, SELL, Signal, SymbolSpecs, sign
from .breakout_strategy import BreakoutParams, previous_candle_signal, _atr_last
from .smc_strategy import (displacement, find_fvgs, find_order_blocks,
                           find_swings, find_sweeps, liquidity_pools,
                           market_bias, premium_discount, structure_events)

try:  # Config is built in parallel; the engine only reads attributes.
    from ..config.settings import AppConfig, load_config  # noqa: F401
except Exception:  # pragma: no cover
    AppConfig = Any  # type: ignore
    load_config = None  # type: ignore

# Confirmation weights (sum = 1.0 before bonuses).
_W_STRUCTURE, _W_ZONE, _W_M1, _W_SWEEP, _W_DISPLACEMENT = 0.25, 0.20, 0.20, 0.20, 0.15
_MIN_CONFIRMATIONS = 3


def _clean(df: pd.DataFrame | None) -> pd.DataFrame:
    if df is None:
        return pd.DataFrame(columns=["time", "open", "high", "low", "close"])
    return df.reset_index(drop=True)


def _atr_series(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high, low, close = df["high"].astype(float), df["low"].astype(float), \
        df["close"].astype(float)
    prev_close = close.shift(1)
    true_range = pd.concat([high - low, (high - prev_close).abs(),
                            (low - prev_close).abs()], axis=1).max(axis=1)
    return true_range.ewm(alpha=1.0 / period, adjust=False).mean()


class MultiTimeframeSignalEngine:
    """Stateful only in diagnostics: ``last_rejection_reasons`` explains the
    most recent ``None`` result (useful for logging/monitoring)."""

    def __init__(self, cfg: Any, specs: SymbolSpecs):
        self.cfg = cfg
        self.specs = specs
        self.last_rejection_reasons: list[str] = []

    # -- helpers ---------------------------------------------------------
    def _reject(self, reasons: list[str]) -> None:
        self.last_rejection_reasons = reasons
        return None

    def _m5_confirmations(self, m5: pd.DataFrame, direction: str,
                          strength: int) -> tuple[dict[str, bool], list[str]]:
        found = {"structure": False, "sweep": False,
                 "displacement": False, "zone_reaction": False}
        notes: list[str] = []
        n = len(m5)
        events = [e for e in structure_events(m5, strength)
                  if e.direction == direction and e.index >= n - 20]
        if events:
            found["structure"] = True
            notes.append(f"M5 {events[-1].kind} {direction} through "
                         f"{events[-1].level:.2f}")
        sweeps = [s for s in find_sweeps(m5, liquidity_pools(m5, strength))
                  if s.direction == direction and s.index >= n - 20]
        if sweeps:
            found["sweep"] = True
            notes.append(f"M5 liquidity sweep of {sweeps[-1].pool_price:.2f} "
                         f"rejected toward {direction}")
        atr_m5 = _atr_last(m5, 14)
        for i in range(max(0, n - 5), n):
            row = m5.iloc[i]
            aligned = float(row["close"]) > float(row["open"]) \
                if direction == BUY else float(row["close"]) < float(row["open"])
            if aligned and displacement(m5, i, atr_m5):
                found["displacement"] = True
                notes.append(f"M5 displacement candle {direction} "
                             f"(body >= 0.8 ATR, >=60% of range)")
                break
        # Zone reaction: last M5 candle overlaps an aligned OB/FVG and
        # closes on the trade side of the zone midpoint in trade direction.
        last = m5.iloc[-1]
        zones = [z for z in find_order_blocks(m5, strength) + find_fvgs(m5)
                 if z.direction == direction]
        for zone in reversed(zones):
            overlaps = float(last["low"]) <= zone.top and \
                float(last["high"]) >= zone.bottom
            midpoint = (zone.top + zone.bottom) / 2.0
            closes_right = float(last["close"]) >= midpoint \
                if direction == BUY else float(last["close"]) <= midpoint
            candle_aligned = float(last["close"]) > float(last["open"]) \
                if direction == BUY else float(last["close"]) < float(last["open"])
            if overlaps and closes_right and candle_aligned:
                found["zone_reaction"] = True
                notes.append(f"M5 reaction at {zone.kind} "
                             f"[{zone.bottom:.2f}, {zone.top:.2f}]")
                break
        return found, notes

    def _m1_trigger(self, m1: pd.DataFrame, direction: str,
                    strength: int) -> tuple[bool, str]:
        last = m1.iloc[-1]
        open_, high, low, close = (float(last["open"]), float(last["high"]),
                                   float(last["low"]), float(last["close"]))
        body = abs(close - open_)
        candle_range = high - low
        if candle_range > 0:
            if direction == BUY:
                wick = min(open_, close) - low
                if close > open_ and wick >= max(body, 0.3 * candle_range):
                    return True, (f"M1 bullish wick rejection "
                                  f"(lower wick {wick:.2f} >= body {body:.2f})")
            else:
                wick = high - max(open_, close)
                if close < open_ and wick >= max(body, 0.3 * candle_range):
                    return True, (f"M1 bearish wick rejection "
                                  f"(upper wick {wick:.2f} >= body {body:.2f})")
        events = [e for e in structure_events(m1, strength)
                  if e.direction == direction and e.index >= len(m1) - 3]
        if events:
            return True, (f"M1 {events[-1].kind} {direction} through "
                          f"{events[-1].level:.2f}")
        return False, "no M1 wick rejection or structure break"

    # -- main entry point -------------------------------------------------
    def evaluate(self, m15: pd.DataFrame, m5: pd.DataFrame, m1: pd.DataFrame,
                 spread_points: float | None = None) -> Signal | None:
        """Return a Signal if every gate passes, else ``None`` (with the
        blocking reasons in ``self.last_rejection_reasons``)."""
        cfg = self.cfg
        strength = int(getattr(cfg, "swing_strength", 2))
        max_spread = float(getattr(cfg, "max_spread_points", 50.0))
        min_quality = float(getattr(cfg, "min_signal_quality", 0.6))
        min_rr = float(getattr(cfg, "min_rr", 1.5))
        m15, m5, m1 = _clean(m15), _clean(m5), _clean(m1)
        reasons: list[str] = []

        if min(len(m15), len(m5), len(m1)) < 20:
            return self._reject(["insufficient candles "
                                 f"(M15={len(m15)}, M5={len(m5)}, M1={len(m1)}, need >=20)"])
        if spread_points is not None and spread_points > max_spread:
            return self._reject([f"spread {spread_points:.0f} points exceeds "
                                 f"max {max_spread:.0f}"])

        bias = market_bias(m15, strength)
        if bias == 0:
            return self._reject(["M15 bias is neutral (no HH/HL or LH/LL)"])
        direction = BUY if bias > 0 else SELL
        s = sign(direction)
        reasons.append(f"M15 bias {'bullish HH/HL' if bias > 0 else 'bearish LH/LL'}"
                       f" -> only {direction}")

        # Volatility band: current M1 ATR vs its own recent median.
        atr_m1_series = _atr_series(m1, 14)
        atr_m1 = float(atr_m1_series.iloc[-1])
        median_atr = float(atr_m1_series.tail(50).median())
        if not (atr_m1 > 0) or not (median_atr > 0):
            return self._reject(["M1 ATR unavailable"])
        atr_ratio = atr_m1 / median_atr
        if not (0.5 <= atr_ratio <= 2.5):
            return self._reject([f"M1 ATR {atr_m1:.2f} is {atr_ratio:.2f}x its "
                                 f"50-candle median, outside 0.5x-2.5x band"])
        reasons.append(f"M1 ATR {atr_m1:.2f} within volatility band "
                       f"({atr_ratio:.2f}x median)")

        confirmations, notes = self._m5_confirmations(m5, direction, strength)
        reasons.extend(notes)
        m1_ok, m1_note = self._m1_trigger(m1, direction, strength)
        if m1_ok:
            reasons.append(m1_note)
        count = sum(confirmations.values()) + (1 if m1_ok else 0)
        if not m1_ok:
            return self._reject(reasons + [m1_note])
        if count < _MIN_CONFIRMATIONS:
            return self._reject(reasons + [f"only {count} confirmations, "
                                           f"need >= {_MIN_CONFIRMATIONS}"])

        # Premium/discount alignment bonus (BUY in discount, SELL in premium).
        pd_info = premium_discount(m15, strength)
        pd_aligned = (direction == BUY and pd_info["zone"] == "discount") or \
            (direction == SELL and pd_info["zone"] == "premium")
        if pd_aligned:
            reasons.append(f"M15 price in {pd_info['zone']} zone "
                           f"(position {pd_info['position']:.2f} of swing range)")

        spread_headroom = 0.5 if spread_points is None else max(
            0.0, 1.0 - float(spread_points) / max_spread) if max_spread > 0 else 0.0
        quality = (
            _W_STRUCTURE * confirmations["structure"]
            + _W_ZONE * confirmations["zone_reaction"]
            + _W_M1 * m1_ok
            + _W_SWEEP * confirmations["sweep"]
            + _W_DISPLACEMENT * confirmations["displacement"]
            + 0.05 * pd_aligned
            + 0.05 * spread_headroom
        )
        quality = max(0.0, min(1.0, quality))
        if quality < min_quality:
            return self._reject(reasons + [f"quality {quality:.2f} below "
                                           f"min {min_quality:.2f} "
                                           f"({count} confirmations)"])

        # Entry at last M1 close. SL beyond the most recent confirmed M1
        # swing on the protective side (within 3 ATR), else 1 ATR away;
        # never closer than 0.3 ATR.
        entry = float(m1["close"].iloc[-1])
        swings = find_swings(m1, strength)
        if direction == BUY:
            candidates = [sw.price for sw in swings if sw.kind == "low"
                          and sw.price < entry and sw.index >= len(m1) - 30]
            stop_loss = (max(candidates) - 0.1 * atr_m1) if candidates \
                else entry - atr_m1
            if entry - stop_loss > 3.0 * atr_m1:
                stop_loss = entry - atr_m1
            if entry - stop_loss < 0.3 * atr_m1:
                stop_loss = entry - 0.5 * atr_m1
        else:
            candidates = [sw.price for sw in swings if sw.kind == "high"
                          and sw.price > entry and sw.index >= len(m1) - 30]
            stop_loss = (min(candidates) + 0.1 * atr_m1) if candidates \
                else entry + atr_m1
            if stop_loss - entry > 3.0 * atr_m1:
                stop_loss = entry + atr_m1
            if stop_loss - entry < 0.3 * atr_m1:
                stop_loss = entry + 0.5 * atr_m1
        # Minimum stop distance: never tighter than 1.5x the spread (a stop
        # inside the spread is noise, and sizing would explode the volume)
        # nor tighter than 0.5x M1 ATR. Widen the stop; TP follows by RR.
        spread_price = (float(spread_points) * self.specs.point
                        if spread_points is not None else 0.0)
        min_distance = max(0.5 * atr_m1, 1.5 * spread_price)
        if abs(entry - stop_loss) < min_distance:
            stop_loss = entry - s * min_distance
            reasons.append(f"stop widened to minimum distance {min_distance:.2f} "
                           f"(spread/ATR floor)")
        risk_distance = abs(entry - stop_loss)
        if risk_distance <= 0 or not math.isfinite(risk_distance):
            return self._reject(reasons + ["invalid stop distance"])
        target_r = max(2.0, min_rr)
        take_profit = entry + s * target_r * risk_distance
        rr = abs(take_profit - entry) / risk_distance
        if rr < min_rr:
            return self._reject(reasons + [f"RR {rr:.2f} below min {min_rr:.2f}"])

        reasons.append(f"{count} confirmations, quality {quality:.2f}, "
                       f"spread {spread_points if spread_points is not None else 'unknown'}"
                       f"/{max_spread:.0f} points, TP at {target_r:.2f}R")
        self.last_rejection_reasons = []
        return Signal(direction=direction, entry=entry,
                      stop_loss=float(stop_loss), take_profit=float(take_profit),
                      timestamp=m1["time"].iloc[-1] if "time" in m1.columns else None,
                      strategy="smc_mtf", quality=quality, reasons=reasons,
                      symbol=self.specs.symbol)


def combined_signal(m15: pd.DataFrame, m5: pd.DataFrame, m1: pd.DataFrame,
                    cfg: Any, specs: SymbolSpecs,
                    spread_points: float | None = None) -> Signal | None:
    """SMC multi-timeframe signal first; otherwise a previous-candle
    breakout on M1, but only if it aligns with a non-zero M15 bias and its
    quality meets ``cfg.min_signal_quality``."""
    engine = MultiTimeframeSignalEngine(cfg, specs)
    signal = engine.evaluate(m15, m5, m1, spread_points)
    if signal is not None:
        return signal
    bias = market_bias(_clean(m15), int(getattr(cfg, "swing_strength", 2)))
    if bias == 0:
        return None
    breakout = previous_candle_signal(
        m1, cfg, specs,
        BreakoutParams(buffer_points=float(
            getattr(cfg, "entry_buffer_points", 10.0))),
        spread_points)
    if breakout is None:
        return None
    if sign(breakout.direction) != bias:
        return None
    if breakout.quality < float(getattr(cfg, "min_signal_quality", 0.6)):
        return None
    breakout.reasons.append(f"breakout aligned with M15 bias {bias:+d} "
                            f"(SMC engine: {'; '.join(engine.last_rejection_reasons)})")
    return breakout
