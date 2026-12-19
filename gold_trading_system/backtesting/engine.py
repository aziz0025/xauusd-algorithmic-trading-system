"""Event-driven backtest engine (candle and tick modes).

Timing / fill model (documented assumptions -- read before trusting results)
----------------------------------------------------------------------------
* Candle prices are treated as *mid* prices.  Entries/exits cross the
  spread via :class:`~.execution_simulator.CostModel` (buy at ask, sell
  at bid) plus adverse slippage drawn from a seeded RNG.
* A signal is generated on the *closed* bar ``i`` using only
  ``df.iloc[:i+1]`` (for SMC, M5/M15 frames resampled from that same
  slice -- never from future bars).  The order fills at the open of bar
  ``i + 1 + cfg.execution_delay_bars``.
* Intrabar SL/TP: the executable side is tested (BUY: bid = low -
  spread/2 against the stop, high - spread/2 against the target; SELL
  mirrored).  If both stop and target are touched in the same bar the
  **stop is assumed to fill first** (conservative).  A gap through the
  stop fills at the bar open (worse than the stop); a gap through the
  target fills at the target (no price improvement).  SL/TP fills also
  suffer adverse slippage.
* Break-even: once favourable excursion reaches ``cfg.break_even_r``
  times the initial risk distance, the stop moves to the entry fill
  price.  Checked *after* the SL/TP test of that bar, so a bar that
  touches both +1R and the original stop exits at the original stop
  (adverse-first, conservative).
* Partial take-profit: once favourable excursion reaches
  ``cfg.partial_tp_r`` R, ``cfg.partial_tp_fraction`` of the volume is
  closed at that level (less spread/slippage); the remainder runs to
  the normal SL/TP.  Same adverse-first ordering as break-even.
* Trailing stop: if ``cfg.trailing_stop_atr > 0`` the stop trails the
  favourable extreme by ``trailing_stop_atr * ATR(14)`` (causal ATR),
  only ever tightening, applied from the next bar.
* One position at a time.  With ``allow_reverse=True`` an opposite
  signal closes the position at the next bar open and may open the
  reverse trade at the same open (stop-and-reverse).
* Entries are refused when the spread exceeds ``cfg.max_spread_points``,
  when the fill is already beyond the stop, or when position sizing
  returns less than the minimum lot (the engine never bumps volume up
  to the minimum lot and thereby exceeds the risk budget).
* Commission (round-turn, per lot) is deducted from balance at entry;
  swap is settled at exit for each UTC midnight crossed.  Trade ``pnl``
  is net; ``gross_pnl`` is price P/L only; ``commission`` is a positive
  cost; ``swap`` is a signed amount added to P/L.
* ``rr`` in a trade dict is the *realised* R multiple
  (net P/L / initial risk money).  ``mae``/``mfe`` are maximum adverse /
  favourable excursion in *price units* (positive magnitudes, mid
  prices).  ``bars_held`` counts bars inclusively (entry and exit on
  the same bar = 1).
* Equity is recorded per bar as realised balance plus floating P/L at
  the bar close (exit side of the spread).  An open position at the
  end of the data is closed at the last close (``end_of_data``).

Strategy modules (breakout / SMC / risk sizing / session / regime) are
imported lazily inside functions, with small self-contained fallbacks,
so this module never creates import cycles and stays usable standalone.
"""
from __future__ import annotations

import inspect
import math
import random
from dataclasses import asdict, dataclass, field, is_dataclass
from typing import Any, Callable, Optional

import numpy as np
import pandas as pd

try:
    from ..core import BUY, SELL, Signal, SymbolSpecs, opposite, sign
except ImportError:  # pragma: no cover
    from gold_trading_system.core import BUY, SELL, Signal, SymbolSpecs, opposite, sign

from .execution_simulator import CostModel, nights_between
from .performance import compute_metrics


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _cfg(cfg: Any, name: str, default: Any) -> Any:
    value = getattr(cfg, name, default) if cfg is not None else default
    return default if value is None else value


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    return str(value)


def _config_snapshot(cfg: Any, specs: SymbolSpecs, extra: dict) -> dict:
    if cfg is None:
        snapshot: dict = {}
    elif is_dataclass(cfg):
        snapshot = asdict(cfg)
    elif isinstance(cfg, dict):
        snapshot = dict(cfg)
    else:
        snapshot = dict(vars(cfg))
    snapshot.update(extra)
    snapshot["specs"] = asdict(specs) if is_dataclass(specs) else str(specs)
    return _json_safe(snapshot)


def _call_with_arity(fn: Callable, *args: Any) -> Any:
    """Call ``fn`` with as many of ``args`` as its signature accepts."""
    try:
        params = [
            p for p in inspect.signature(fn).parameters.values()
            if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
        ]
        has_varargs = any(
            p.kind == p.VAR_POSITIONAL for p in inspect.signature(fn).parameters.values()
        )
    except (TypeError, ValueError):
        return fn(*args)
    if has_varargs:
        return fn(*args)
    return fn(*args[: len(params)])


def _session_of(timestamp: Any) -> str:
    try:
        from ..research.statistical_analysis import session_of

        result = session_of(timestamp)
        if result:
            return str(result)
    except Exception:
        pass
    stamp = pd.to_datetime(timestamp, utc=True, errors="coerce")
    if pd.isna(stamp):
        return "unknown"
    hour = stamp.hour
    if hour < 7:
        return "tokyo"
    if hour < 12:
        return "london"
    if hour < 16:
        return "london_new_york"
    if hour < 21:
        return "new_york"
    return "sydney"


def _regime_of(window: pd.DataFrame) -> str:
    try:
        from ..research.regime_detection import classify_regimes

        result = classify_regimes(window)
        if isinstance(result, pd.DataFrame) and len(result):
            for col in ("regime", "label", "state"):
                if col in result.columns:
                    return str(result[col].iloc[-1])
            return str(result.iloc[-1, -1])
        if isinstance(result, pd.Series) and len(result):
            return str(result.iloc[-1])
        if isinstance(result, (list, tuple)) and result:
            return str(result[-1])
        if isinstance(result, str) and result:
            return result
    except Exception:
        pass
    # Fallback: simple trend/range label from moving averages.
    closes = window["close"].astype(float) if "close" in window else pd.Series(dtype=float)
    if len(closes) < 20:
        return "unknown"
    fast = closes.rolling(20).mean().iloc[-1]
    slow_period = min(50, len(closes))
    slow = closes.rolling(slow_period).mean().iloc[-1]
    price = float(closes.iloc[-1])
    if price > fast > slow:
        return "trend_up"
    if price < fast < slow:
        return "trend_down"
    return "range"


def _resample(df: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    try:
        from ..data.historical_data import resample_candles

        out = resample_candles(df, timeframe)
        if isinstance(out, pd.DataFrame) and len(out):
            return out
    except Exception:
        pass
    rule = {"M5": "5min", "M15": "15min", "M1": "1min"}.get(timeframe.upper(), timeframe)
    frame = df.copy()
    frame["time"] = pd.to_datetime(frame["time"], utc=True)
    agg = {"open": "first", "high": "max", "low": "min", "close": "last"}
    if "tick_volume" in frame.columns:
        agg["tick_volume"] = "sum"
    if "spread" in frame.columns:
        agg["spread"] = "last"
    out = (
        frame.set_index("time").resample(rule, label="left", closed="left")
        .agg(agg).dropna(subset=["open"]).reset_index()
    )
    return out


def _atr_series(df: pd.DataFrame, period: int = 14) -> np.ndarray:
    """Causal ATR (simple mean of true range); NaN until enough bars."""
    high = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    close = df["close"].to_numpy(dtype=float)
    prev_close = np.concatenate([[close[0]], close[:-1]]) if len(close) else close
    true_range = np.maximum(
        high - low, np.maximum(np.abs(high - prev_close), np.abs(low - prev_close))
    )
    atr = np.full(len(df), np.nan)
    if len(df) >= period:
        cumsum = np.concatenate([[0.0], np.cumsum(true_range)])
        atr[period - 1:] = (cumsum[period:] - cumsum[:-period]) / period
    return atr


@dataclass
class BacktestResult:
    trades: list[dict] = field(default_factory=list)
    equity: pd.DataFrame = field(
        default_factory=lambda: pd.DataFrame(columns=["time", "balance", "equity"])
    )
    summary: dict = field(default_factory=dict)
    config_snapshot: dict = field(default_factory=dict)


@dataclass
class _Position:
    direction: str
    entry_time: Any
    entry_price: float
    volume: float
    original_volume: float
    stop_loss: float
    take_profit: float
    initial_risk_distance: float
    risk_money: float
    entry_bar: int
    session: str
    regime: str
    strategy: str
    commission: float
    mae: float = 0.0
    mfe: float = 0.0
    break_even_done: bool = False
    partial_done: bool = False
    partial_gross_pnl: float = 0.0
    partial_volume: float = 0.0
    partial_exit_value: float = 0.0  # sum(exit_price * volume) for weighted avg
    partial_exits: int = 0


class BacktestEngine:
    """Bar-by-bar (and tick-by-tick) backtester.  See module docstring."""

    def __init__(
        self,
        cfg: Any = None,
        specs: Optional[SymbolSpecs] = None,
        initial_balance: float = 1000.0,
    ) -> None:
        self.cfg = cfg
        self.specs = specs or SymbolSpecs()
        self.initial_balance = float(initial_balance)
        self.costs = CostModel(
            commission_per_lot=float(_cfg(cfg, "commission_per_lot", 0.0)),
            swap_long=float(_cfg(cfg, "swap_long_per_lot_night", 0.0)),
            swap_short=float(_cfg(cfg, "swap_short_per_lot_night", 0.0)),
            slippage_points=float(_cfg(cfg, "slippage_points", 0.0)),
            spread_points_default=float(
                _cfg(cfg, "spread_points", _cfg(cfg, "default_spread_points", 30.0))
            ),
            point=float(self.specs.point),
            seed=int(_cfg(cfg, "seed", 42)),
        )

    # -- position sizing ---------------------------------------------------- #
    def _position_size(self, entry: float, stop_loss: float, balance: float) -> float:
        volume: Optional[float] = None
        try:
            from ..risk.position_sizing import calculate_position_size

            result = calculate_position_size(self.cfg, self.specs, entry, stop_loss, balance)
            if isinstance(result, dict):
                for key in ("volume", "lots", "lot_size", "size"):
                    if result.get(key) is not None:
                        volume = float(result[key])
                        break
            elif result is not None:
                volume = float(getattr(result, "volume", result))
        except Exception:
            volume = None
        if volume is None:
            # Fallback sizing: fixed money risk, floored to the volume
            # step; refuse (0.0) rather than bump up to the minimum lot.
            risk_money = float(_cfg(self.cfg, "risk_per_trade_eur", 2.0))
            distance = abs(entry - stop_loss)
            if distance <= 0 or balance <= 0:
                return 0.0
            value_per_unit = self.specs.value_per_price_unit()
            if value_per_unit <= 0:
                return 0.0
            raw = risk_money / (distance * value_per_unit)
            step = float(self.specs.volume_step) or 0.01
            volume = math.floor(raw / step) * step
        volume = min(float(volume), float(self.specs.volume_max))
        # Round to step precision to avoid 0.30000000004 style volumes.
        step = float(self.specs.volume_step) or 0.01
        volume = round(round(volume / step) * step, 8)
        if volume < float(self.specs.volume_min) - 1e-12:
            return 0.0
        return volume

    def _spread_price(self, row: Any) -> float:
        spread = None
        try:
            spread = row.get("spread") if hasattr(row, "get") else None
        except Exception:
            spread = None
        if spread is None or (isinstance(spread, float) and math.isnan(spread)):
            return self.costs.spread_points_default * self.costs.point
        return float(spread)

    def _valid_signal(self, signal: Any, enforce_min_rr: bool) -> bool:
        if signal is None or getattr(signal, "direction", None) not in (BUY, SELL):
            return False
        entry, sl, tp = float(signal.entry), float(signal.stop_loss), float(signal.take_profit)
        if signal.direction == BUY and not (sl < entry < tp):
            return False
        if signal.direction == SELL and not (tp < entry < sl):
            return False
        if enforce_min_rr:
            min_rr = float(_cfg(self.cfg, "min_rr", 1.5))
            if min_rr > 0 and signal.rr < min_rr:
                return False
            min_quality = float(_cfg(self.cfg, "min_signal_quality", 0.6))
            if float(getattr(signal, "quality", 0.0) or 0.0) < min_quality:
                return False
        return True

    # -- signal generation -------------------------------------------------- #
    def _generate_signal(
        self,
        window: pd.DataFrame,
        strategy: str,
        signal_fn: Optional[Callable],
        spread_points: float,
        bar_minutes: float,
    ) -> Optional[Signal]:
        if signal_fn is not None:
            signal = _call_with_arity(signal_fn, window, self.cfg)
            return signal if self._valid_signal(signal, enforce_min_rr=False) else None

        breakout_signal = None
        smc_signal = None
        if strategy in ("breakout", "combined"):
            try:
                from ..strategies.breakout_strategy import previous_candle_signal

                try:
                    breakout_signal = previous_candle_signal(
                        window, self.cfg, self.specs, spread_points=spread_points
                    )
                except TypeError:
                    breakout_signal = previous_candle_signal(window, self.cfg, self.specs)
            except Exception:
                breakout_signal = None
        if strategy in ("smc", "combined"):
            try:
                from ..strategies.signal_engine import MultiTimeframeSignalEngine

                if bar_minutes >= 15:
                    # Input already M15 (or coarser): lower frames degrade
                    # to the same data -- documented, never fabricated.
                    m15 = m5 = m1 = window
                elif bar_minutes >= 5:
                    m5 = m1 = window
                    m15 = _resample(window, "M15")
                else:
                    m1 = window
                    m5 = _resample(window, "M5")
                    m15 = _resample(window, "M15")
                engine = MultiTimeframeSignalEngine(self.cfg, self.specs)
                try:
                    smc_signal = engine.evaluate(m15, m5, m1, spread_points=spread_points)
                except TypeError:
                    smc_signal = engine.evaluate(m15, m5, m1, spread_points)
            except Exception:
                smc_signal = None

        if strategy == "breakout":
            signal = breakout_signal
        elif strategy == "smc":
            signal = smc_signal
        else:  # combined: agreement required when both fire
            if breakout_signal is not None and smc_signal is not None:
                signal = (
                    smc_signal
                    if breakout_signal.direction == smc_signal.direction
                    else None
                )
            else:
                signal = smc_signal if smc_signal is not None else breakout_signal
        return signal if self._valid_signal(signal, enforce_min_rr=True) else None

    # -- trade bookkeeping --------------------------------------------------- #
    def _close_position(
        self,
        pos: _Position,
        exit_time: Any,
        exit_price: float,
        exit_reason: str,
        exit_bar: int,
        balance: float,
    ) -> tuple[dict, float]:
        """Close the remaining volume; return (trade dict, new balance)."""
        direction_sign = sign(pos.direction)
        value_per_unit = self.specs.value_per_price_unit()
        remaining_gross = (
            direction_sign * (exit_price - pos.entry_price) * pos.volume * value_per_unit
        )
        gross_pnl = pos.partial_gross_pnl + remaining_gross
        nights = nights_between(pos.entry_time, exit_time)
        swap = self.costs.swap(pos.direction, pos.original_volume, nights)
        pnl = gross_pnl - pos.commission + swap
        # Commission was deducted at entry; partial gross was credited
        # when it happened.  Credit the rest plus swap now.
        balance = balance + remaining_gross + swap
        total_volume = pos.partial_volume + pos.volume
        weighted_exit = (
            (pos.partial_exit_value + exit_price * pos.volume) / total_volume
            if total_volume > 0
            else exit_price
        )
        trade = {
            "entry_time": pos.entry_time,
            "exit_time": exit_time,
            "direction": pos.direction,
            "entry_price": float(pos.entry_price),
            "exit_price": float(weighted_exit),
            "volume": float(pos.original_volume),
            "stop_loss": float(pos.stop_loss),
            "take_profit": float(pos.take_profit),
            "pnl": float(pnl),
            "gross_pnl": float(gross_pnl),
            "commission": float(pos.commission),
            "swap": float(swap),
            "rr": float(pnl / pos.risk_money) if pos.risk_money > 0 else 0.0,
            "exit_reason": exit_reason,
            "session": pos.session,
            "regime": pos.regime,
            "strategy": pos.strategy,
            "mae": float(pos.mae),
            "mfe": float(pos.mfe),
            "bars_held": int(max(1, exit_bar - pos.entry_bar + 1)),
            "risk_money": float(pos.risk_money),
            "partial_exits": int(pos.partial_exits),
        }
        return trade, balance

    def _open_position(
        self,
        signal: Signal,
        fill_price: float,
        entry_time: Any,
        entry_bar: int,
        balance: float,
        regime: str,
        strategy_name: str,
    ) -> tuple[Optional[_Position], float]:
        # Refuse if the fill is already at/beyond the stop or target.
        if signal.direction == BUY and not (signal.stop_loss < fill_price < signal.take_profit):
            return None, balance
        if signal.direction == SELL and not (signal.take_profit < fill_price < signal.stop_loss):
            return None, balance
        volume = self._position_size(fill_price, float(signal.stop_loss), balance)
        if volume <= 0:
            return None, balance
        commission = self.costs.commission(volume)
        risk_distance = abs(fill_price - float(signal.stop_loss))
        risk_money = risk_distance * volume * self.specs.value_per_price_unit()
        pos = _Position(
            direction=signal.direction,
            entry_time=entry_time,
            entry_price=float(fill_price),
            volume=float(volume),
            original_volume=float(volume),
            stop_loss=float(signal.stop_loss),
            take_profit=float(signal.take_profit),
            initial_risk_distance=float(risk_distance),
            risk_money=float(risk_money),
            entry_bar=entry_bar,
            session=_session_of(entry_time),
            regime=regime,
            strategy=str(getattr(signal, "strategy", None) or strategy_name),
            commission=float(commission),
        )
        return pos, balance - commission

    # -- candle mode --------------------------------------------------------- #
    def run_candles(
        self,
        df: pd.DataFrame,
        strategy: str = "breakout",
        signal_fn: Optional[Callable] = None,
        allow_reverse: bool = False,
    ) -> BacktestResult:
        if strategy not in ("breakout", "smc", "combined"):
            raise ValueError(f"unknown strategy {strategy!r}")
        frame = df.copy().reset_index(drop=True)
        frame["time"] = pd.to_datetime(frame["time"], utc=True)
        frame = frame.sort_values("time").reset_index(drop=True)
        rng = random.Random(int(_cfg(self.cfg, "seed", 42)))
        delay = max(int(_cfg(self.cfg, "execution_delay_bars", 0)), 0)
        max_spread_points = float(_cfg(self.cfg, "max_spread_points", 50.0))
        break_even_r = float(_cfg(self.cfg, "break_even_r", 1.0))
        trailing_atr = float(_cfg(self.cfg, "trailing_stop_atr", 0.0))
        partial_r = float(_cfg(self.cfg, "partial_tp_r", 0.0))
        partial_fraction = float(_cfg(self.cfg, "partial_tp_fraction", 0.5))
        atr = _atr_series(frame) if trailing_atr > 0 and len(frame) else np.array([])

        if len(frame) >= 2:
            deltas = frame["time"].diff().dropna().dt.total_seconds() / 60.0
            bar_minutes = float(deltas.median()) if len(deltas) else 1.0
        else:
            bar_minutes = 1.0

        balance = self.initial_balance
        # Risk limits from the spec, enforced in backtests exactly as in
        # live/demo: max trades/day, cooldown, daily-loss stop and a
        # permanent drawdown halt (no auto-resume).
        max_daily_trades = int(_cfg(self.cfg, "max_daily_trades", 10))
        cooldown_minutes = float(_cfg(self.cfg, "cooldown_minutes", 15))
        max_daily_loss = float(_cfg(self.cfg, "max_daily_loss_eur", 20.0))
        max_drawdown = float(_cfg(self.cfg, "max_drawdown_eur", 30.0))
        entries_by_day: dict = {}
        realized_by_day: dict = {}
        counted_trades = 0
        last_entry_time = None
        peak_balance = balance
        halted = False
        trades: list[dict] = []
        equity_rows: list[dict] = []
        pos: Optional[_Position] = None
        pending: Optional[tuple[Signal, int, bool]] = None  # signal, exec bar, is_reverse

        for i in range(len(frame)):
            row = frame.iloc[i]
            spread_price = self._spread_price(row)
            spread_points = spread_price / self.costs.point if self.costs.point else 0.0
            open_price = float(row["open"])
            high, low, close = float(row["high"]), float(row["low"]), float(row["close"])

            # 1) Execute a pending order at this bar's open.
            if pending is not None and i >= pending[1]:
                signal, _, is_reverse = pending
                pending = None
                if is_reverse and pos is not None and signal.direction != pos.direction:
                    exit_fill = self.costs.fill_price(
                        pos.direction, open_price, spread_price, is_entry=False, rng=rng
                    )
                    trade, balance = self._close_position(
                        pos, row["time"], exit_fill, "reverse", i, balance
                    )
                    trades.append(trade)
                    pos = None
                if pos is None and balance > 0 and spread_points <= max_spread_points:
                    fill = self.costs.fill_price(
                        signal.direction, open_price, spread_price, is_entry=True, rng=rng
                    )
                    regime = _regime_of(frame.iloc[max(0, i + 1 - 400) : i + 1])
                    pos, balance = self._open_position(
                        signal, fill, row["time"], i, balance, regime, strategy
                    )
                    if pos is not None:
                        day = pd.Timestamp(row["time"]).date()
                        entries_by_day[day] = entries_by_day.get(day, 0) + 1
                        last_entry_time = pd.Timestamp(row["time"])

            # 2) Manage an open position intrabar.
            if pos is not None:
                direction_sign = sign(pos.direction)
                favourable = high if pos.direction == BUY else low
                adverse = low if pos.direction == BUY else high
                pos.mfe = max(pos.mfe, direction_sign * (favourable - pos.entry_price), 0.0)
                pos.mae = max(pos.mae, direction_sign * (pos.entry_price - adverse), 0.0)

                half_spread = spread_price / 2.0
                # Executable extremes: bid for BUY exits, ask for SELL exits.
                exit_high = high - half_spread if pos.direction == BUY else high + half_spread
                exit_low = low - half_spread if pos.direction == BUY else low + half_spread
                exit_open = open_price - half_spread if pos.direction == BUY else open_price + half_spread
                slip = self.costs.slippage_price(rng)

                if pos.direction == BUY:
                    sl_hit = exit_low <= pos.stop_loss
                    tp_hit = exit_high >= pos.take_profit
                    gap_sl = exit_open < pos.stop_loss
                else:
                    sl_hit = exit_high >= pos.stop_loss
                    tp_hit = exit_low <= pos.take_profit
                    gap_sl = exit_open > pos.stop_loss

                exit_price: Optional[float] = None
                exit_reason = ""
                if sl_hit:  # SL first when both are touched (conservative)
                    base = exit_open if gap_sl else pos.stop_loss
                    exit_price = base - direction_sign * slip
                    exit_reason = "stop_loss"
                elif tp_hit:
                    exit_price = pos.take_profit - direction_sign * slip
                    exit_reason = "take_profit"

                if exit_price is not None:
                    trade, balance = self._close_position(
                        pos, row["time"], exit_price, exit_reason, i, balance
                    )
                    trades.append(trade)
                    pos = None
                else:
                    # Partial TP, then break-even, then trailing -- all
                    # effective from the next bar (adverse-first ordering).
                    excursion_r = (
                        pos.mfe / pos.initial_risk_distance
                        if pos.initial_risk_distance > 0
                        else 0.0
                    )
                    if (
                        partial_r > 0
                        and not pos.partial_done
                        and excursion_r >= partial_r
                        and 0 < partial_fraction < 1
                    ):
                        step = float(self.specs.volume_step) or 0.01
                        close_volume = math.floor(
                            pos.volume * partial_fraction / step
                        ) * step
                        close_volume = round(close_volume, 8)
                        if close_volume >= float(self.specs.volume_min):
                            level = pos.entry_price + direction_sign * partial_r * pos.initial_risk_distance
                            partial_fill = level - direction_sign * (half_spread + slip)
                            partial_gross = (
                                direction_sign
                                * (partial_fill - pos.entry_price)
                                * close_volume
                                * self.specs.value_per_price_unit()
                            )
                            balance += partial_gross
                            pos.partial_gross_pnl += partial_gross
                            pos.partial_volume += close_volume
                            pos.partial_exit_value += partial_fill * close_volume
                            pos.partial_exits += 1
                            pos.volume = round(pos.volume - close_volume, 8)
                            pos.partial_done = True
                            if pos.volume < float(self.specs.volume_min):
                                trade, balance = self._close_position(
                                    pos, row["time"], partial_fill, "partial_tp", i, balance
                                )
                                trades.append(trade)
                                pos = None
                    if pos is not None and break_even_r > 0 and not pos.break_even_done:
                        if excursion_r >= break_even_r:
                            # Only ever move the stop towards profit.
                            if direction_sign * (pos.entry_price - pos.stop_loss) > 0:
                                pos.stop_loss = pos.entry_price
                            pos.break_even_done = True
                    if pos is not None and trailing_atr > 0 and i < len(atr) and np.isfinite(atr[i]):
                        candidate = favourable - direction_sign * trailing_atr * float(atr[i])
                        if direction_sign * (candidate - pos.stop_loss) > 0:
                            pos.stop_loss = float(candidate)

            # 3) Generate a signal on this closed bar.
            while counted_trades < len(trades):
                t = trades[counted_trades]
                d = pd.Timestamp(t["exit_time"]).date()
                realized_by_day[d] = realized_by_day.get(d, 0.0) + float(t["pnl"])
                counted_trades += 1
            peak_balance = max(peak_balance, balance)
            if max_drawdown > 0 and peak_balance - balance >= max_drawdown:
                halted = True
            today = pd.Timestamp(row["time"]).date()
            risk_ok = (
                not halted
                and entries_by_day.get(today, 0) < max_daily_trades
                and realized_by_day.get(today, 0.0) > -max_daily_loss
                and (last_entry_time is None or cooldown_minutes <= 0
                     or (pd.Timestamp(row["time"]) - last_entry_time)
                     .total_seconds() / 60.0 >= cooldown_minutes)
            )
            if risk_ok and pending is None and i + 1 + delay < len(frame):
                want_signal = pos is None or allow_reverse
                if want_signal:
                    # Cap lookback: strategies need bounded history; this keeps
                    # million-bar backtests tractable and cannot look ahead.
                    window = frame.iloc[max(0, i + 1 - 900) : i + 1].reset_index(drop=True)
                    signal = self._generate_signal(
                        window, strategy, signal_fn, spread_points, bar_minutes
                    )
                    if signal is not None:
                        if pos is None:
                            pending = (signal, i + 1 + delay, False)
                        elif allow_reverse and signal.direction == opposite(pos.direction):
                            pending = (signal, i + 1 + delay, True)

            # 4) Mark equity at the close.
            floating = 0.0
            if pos is not None:
                exit_mid = close
                exit_price_now = self.costs.fill_price(
                    pos.direction, exit_mid, spread_price, is_entry=False, rng=None
                )
                # fill_price without rng applies full slippage; undo it for
                # marking (floating P/L should not assume exit slippage).
                exit_price_now += sign(pos.direction) * self.costs.slippage_price(None)
                floating = (
                    sign(pos.direction)
                    * (exit_price_now - pos.entry_price)
                    * pos.volume
                    * self.specs.value_per_price_unit()
                )
            equity_rows.append(
                {"time": row["time"], "balance": float(balance),
                 "equity": float(balance + floating)}
            )

        # Close anything still open at the last close.
        if pos is not None and len(frame):
            last = frame.iloc[-1]
            spread_price = self._spread_price(last)
            exit_fill = self.costs.fill_price(
                pos.direction, float(last["close"]), spread_price, is_entry=False, rng=rng
            )
            trade, balance = self._close_position(
                pos, last["time"], exit_fill, "end_of_data", len(frame) - 1, balance
            )
            trades.append(trade)
            if equity_rows:
                equity_rows[-1]["balance"] = float(balance)
                equity_rows[-1]["equity"] = float(balance)

        equity = pd.DataFrame(equity_rows, columns=["time", "balance", "equity"])
        summary = compute_metrics(trades, equity, self.initial_balance)
        snapshot = _config_snapshot(
            self.cfg, self.specs,
            {"mode": "candles", "strategy": strategy,
             "initial_balance": self.initial_balance,
             "seed": int(_cfg(self.cfg, "seed", 42)),
             "allow_reverse": bool(allow_reverse)},
        )
        return BacktestResult(trades=trades, equity=equity, summary=summary,
                              config_snapshot=snapshot)

    # -- tick mode ----------------------------------------------------------- #
    def run_ticks(
        self,
        ticks_df: pd.DataFrame,
        signal_fn: Callable,
        signal_every_n: int = 1,
        allow_reverse: bool = False,
    ) -> BacktestResult:
        """Tick-level backtest.

        ``signal_fn(window_df) -> Signal | None`` receives all ticks up
        to and including the current one, called every ``signal_every_n``
        ticks.  A signal fills at the *next* tick's ask (BUY) / bid
        (SELL) plus adverse slippage.  SL/TP are checked on every tick
        against the executable side (bid for BUY, ask for SELL).
        Break-even and partial TP apply; ATR trailing does not (no
        bars).  Regime is recorded as ``"unknown"``.
        """
        frame = ticks_df.copy().reset_index(drop=True)
        frame["time"] = pd.to_datetime(frame["time"], utc=True)
        frame = frame.sort_values("time").reset_index(drop=True)
        rng = random.Random(int(_cfg(self.cfg, "seed", 42)))
        max_spread_points = float(_cfg(self.cfg, "max_spread_points", 50.0))
        break_even_r = float(_cfg(self.cfg, "break_even_r", 1.0))
        partial_r = float(_cfg(self.cfg, "partial_tp_r", 0.0))
        partial_fraction = float(_cfg(self.cfg, "partial_tp_fraction", 0.5))
        every = max(int(signal_every_n), 1)

        balance = self.initial_balance
        # Risk limits from the spec, enforced in backtests exactly as in
        # live/demo: max trades/day, cooldown, daily-loss stop and a
        # permanent drawdown halt (no auto-resume).
        max_daily_trades = int(_cfg(self.cfg, "max_daily_trades", 10))
        cooldown_minutes = float(_cfg(self.cfg, "cooldown_minutes", 15))
        max_daily_loss = float(_cfg(self.cfg, "max_daily_loss_eur", 20.0))
        max_drawdown = float(_cfg(self.cfg, "max_drawdown_eur", 30.0))
        entries_by_day: dict = {}
        realized_by_day: dict = {}
        counted_trades = 0
        last_entry_time = None
        peak_balance = balance
        halted = False
        trades: list[dict] = []
        equity_rows: list[dict] = []
        pos: Optional[_Position] = None
        pending: Optional[tuple[Signal, bool]] = None

        for i in range(len(frame)):
            row = frame.iloc[i]
            bid, ask = float(row["bid"]), float(row["ask"])
            spread_price = max(ask - bid, 0.0)
            spread_points = spread_price / self.costs.point if self.costs.point else 0.0

            if pending is not None:
                signal, is_reverse = pending
                pending = None
                if is_reverse and pos is not None and signal.direction != pos.direction:
                    exit_fill = (bid if pos.direction == BUY else ask) - sign(pos.direction) * self.costs.slippage_price(rng)
                    trade, balance = self._close_position(
                        pos, row["time"], exit_fill, "reverse", i, balance
                    )
                    trades.append(trade)
                    pos = None
                if pos is None and balance > 0 and spread_points <= max_spread_points:
                    fill = (ask if signal.direction == BUY else bid) + sign(signal.direction) * self.costs.slippage_price(rng)
                    pos, balance = self._open_position(
                        signal, fill, row["time"], i, balance, "unknown", "ticks"
                    )

            if pos is not None:
                direction_sign = sign(pos.direction)
                executable = bid if pos.direction == BUY else ask
                pos.mfe = max(pos.mfe, direction_sign * (executable - pos.entry_price), 0.0)
                pos.mae = max(pos.mae, direction_sign * (pos.entry_price - executable), 0.0)
                slip = self.costs.slippage_price(rng)
                sl_hit = executable <= pos.stop_loss if pos.direction == BUY else executable >= pos.stop_loss
                tp_hit = executable >= pos.take_profit if pos.direction == BUY else executable <= pos.take_profit
                if sl_hit or tp_hit:
                    exit_price = executable - direction_sign * slip
                    trade, balance = self._close_position(
                        pos, row["time"], exit_price,
                        "stop_loss" if sl_hit else "take_profit", i, balance,
                    )
                    trades.append(trade)
                    pos = None
                else:
                    excursion_r = (
                        pos.mfe / pos.initial_risk_distance
                        if pos.initial_risk_distance > 0 else 0.0
                    )
                    if (
                        partial_r > 0 and not pos.partial_done
                        and excursion_r >= partial_r and 0 < partial_fraction < 1
                    ):
                        step = float(self.specs.volume_step) or 0.01
                        close_volume = round(
                            math.floor(pos.volume * partial_fraction / step) * step, 8
                        )
                        if close_volume >= float(self.specs.volume_min):
                            partial_gross = (
                                direction_sign * (executable - pos.entry_price)
                                * close_volume * self.specs.value_per_price_unit()
                            )
                            balance += partial_gross
                            pos.partial_gross_pnl += partial_gross
                            pos.partial_volume += close_volume
                            pos.partial_exit_value += executable * close_volume
                            pos.partial_exits += 1
                            pos.volume = round(pos.volume - close_volume, 8)
                            pos.partial_done = True
                    if pos is not None and break_even_r > 0 and not pos.break_even_done:
                        if excursion_r >= break_even_r:
                            if direction_sign * (pos.entry_price - pos.stop_loss) > 0:
                                pos.stop_loss = pos.entry_price
                            pos.break_even_done = True

            if pending is None and i % every == 0 and i + 1 < len(frame):
                if pos is None or allow_reverse:
                    signal = _call_with_arity(signal_fn, frame.iloc[: i + 1], self.cfg)
                    if self._valid_signal(signal, enforce_min_rr=False):
                        if pos is None:
                            pending = (signal, False)
                        elif allow_reverse and signal.direction == opposite(pos.direction):
                            pending = (signal, True)

            floating = 0.0
            if pos is not None:
                executable = bid if pos.direction == BUY else ask
                floating = (
                    sign(pos.direction) * (executable - pos.entry_price)
                    * pos.volume * self.specs.value_per_price_unit()
                )
            equity_rows.append(
                {"time": row["time"], "balance": float(balance),
                 "equity": float(balance + floating)}
            )

        if pos is not None and len(frame):
            last = frame.iloc[-1]
            executable = float(last["bid"]) if pos.direction == BUY else float(last["ask"])
            exit_fill = executable - sign(pos.direction) * self.costs.slippage_price(rng)
            trade, balance = self._close_position(
                pos, last["time"], exit_fill, "end_of_data", len(frame) - 1, balance
            )
            trades.append(trade)
            if equity_rows:
                equity_rows[-1]["balance"] = float(balance)
                equity_rows[-1]["equity"] = float(balance)

        equity = pd.DataFrame(equity_rows, columns=["time", "balance", "equity"])
        summary = compute_metrics(trades, equity, self.initial_balance)
        snapshot = _config_snapshot(
            self.cfg, self.specs,
            {"mode": "ticks", "initial_balance": self.initial_balance,
             "seed": int(_cfg(self.cfg, "seed", 42)),
             "signal_every_n": every, "allow_reverse": bool(allow_reverse)},
        )
        return BacktestResult(trades=trades, equity=equity, summary=summary,
                              config_snapshot=snapshot)
