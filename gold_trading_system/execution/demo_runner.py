"""Demo / paper runner: replay candles or poll MT5, safely.

Modes
-----
* Paper replay (default): M1 candles are replayed bar by bar through the
  multi-timeframe signal engine into a :class:`PaperBroker`.  No order can
  leave the machine.
* MT5 demo polling: M1 rates are polled from a connected terminal.  Orders
  are sent only when ``execute_demo=True`` *and* the connector verifies a
  demo account (see :mod:`.mt5_connector`); otherwise signals are dry-run
  and reported as blocked by the broker guard.

Restart recovery: after every processed bar the runner persists
``runner_state.json`` (last processed bar time, open tickets, risk status,
counters) and a ``status.json`` heartbeat.  On restart, bars at or before
``last_processed_time`` rebuild indicator history but are never
re-evaluated, so no duplicate signals are submitted.

Only *closed* bars are evaluated, and the still-forming M5/M15 bucket is
dropped from the resampled frames, so replay has no look-ahead.
"""
from __future__ import annotations

import json
import logging
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

from ..core import OrderResult, Signal, SymbolSpecs, utcnow
from .order_manager import OrderManager

log = logging.getLogger(__name__)


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (datetime,)):
        return obj.isoformat()
    if hasattr(obj, "isoformat") and not isinstance(obj, (str, int, float, bool)):
        try:
            return obj.isoformat()
        except Exception:
            return str(obj)
    if hasattr(obj, "item"):
        try:
            return obj.item()
        except Exception:
            return str(obj)
    return obj


def _parse_time(value: Any) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    text = str(value).strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


class _ManagedBrokerAdapter:
    """Broker view for TradeManager that injects the demo-execution flag
    into close_position (TradeManager itself knows nothing about guards)."""

    def __init__(self, broker: Any, execute_demo: bool) -> None:
        self._broker = broker
        self._execute_demo = execute_demo

    def modify_position(self, ticket: int, **kwargs: Any) -> Any:
        return self._broker.modify_position(ticket, **kwargs)

    def close_position(self, ticket: Any, volume: float | None = None,
                       **kwargs: Any) -> Any:
        kwargs.setdefault("execute_demo", self._execute_demo)
        try:
            return self._broker.close_position(ticket, volume=volume, **kwargs)
        except TypeError:
            kwargs.pop("execute_demo", None)
            return self._broker.close_position(ticket, volume=volume, **kwargs)


class DemoRunner:
    """Bar-by-bar paper replay and MT5 demo polling loop."""

    def __init__(self, cfg: Any, broker: Any, risk_manager: Any = None,
                 news_filter: Any = None, status_path: str | Path | None = None,
                 state_path: str | Path | None = None) -> None:
        self.cfg = cfg
        self.broker = broker
        self.news_filter = news_filter
        state_dir = Path(getattr(cfg, "state_dir", "state") or "state")
        self.status_path = Path(status_path) if status_path else state_dir / "status.json"
        self.state_path = Path(state_path) if state_path else state_dir / "runner_state.json"

        if risk_manager is None:
            try:
                from ..risk.risk_manager import RiskManager

                risk_manager = RiskManager(cfg)
            except Exception as exc:
                log.warning("risk manager unavailable (%s); spread/news gates only", exc)
                risk_manager = None
        self.risk_manager = risk_manager

        self.specs = self._broker_specs()
        self.order_manager = OrderManager(broker, cfg, risk_manager, self.specs)
        self.engine = self._build_engine()
        self.trade_manager = self._build_trade_manager(execute_demo=False)

        self._last_processed: datetime | None = None
        self._cumulative = {"iterations": 0, "signals": 0, "orders": 0,
                            "blocked": 0, "closed": 0}
        self._initial_risk: dict[str, float] = {}
        self._resample_cache: dict[str, Any] = {}
        self._bias = "unavailable"
        self._signal_status = "none"
        self._last_price: float | None = None
        self._last_spread: float | None = None
        self._last_bar_time: Any = None
        self._load_state()

    # ------------------------------------------------------------------
    # construction helpers (lazy imports: parallel modules may be absent)
    # ------------------------------------------------------------------
    def _broker_specs(self) -> SymbolSpecs:
        try:
            return self.broker.symbol_specs()
        except Exception:
            return SymbolSpecs(symbol=getattr(self.cfg, "symbol", "XAUUSD") or "XAUUSD")

    def _build_engine(self) -> Any:
        try:
            from ..strategies.signal_engine import MultiTimeframeSignalEngine

            return MultiTimeframeSignalEngine(self.cfg, self.specs)
        except Exception as exc:
            log.warning("signal engine unavailable: %s", exc)
            return None

    def _build_trade_manager(self, execute_demo: bool) -> Any:
        try:
            from .position_manager import TradeManager

            return TradeManager(
                _ManagedBrokerAdapter(self.broker, execute_demo),
                self.cfg, self.specs)
        except Exception as exc:
            log.info("TradeManager unavailable (break-even management off): %s", exc)
            return None

    @property
    def _is_paper(self) -> bool:
        return bool(getattr(self.broker, "is_paper", False)) or \
            type(self.broker).__name__ == "PaperBroker"

    def _mode(self, execute_demo: bool) -> str:
        if self._is_paper:
            return "paper"
        return "mt5-demo" if execute_demo else "mt5-demo-dry-run"

    # ------------------------------------------------------------------
    # state / status persistence
    # ------------------------------------------------------------------
    def _load_state(self) -> None:
        try:
            state = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if not isinstance(state, dict):
            return
        self._last_processed = _parse_time(state.get("last_processed_time"))
        counters = state.get("counters") or {}
        for key in self._cumulative:
            try:
                self._cumulative[key] = int(counters.get(key, 0) or 0)
            except (TypeError, ValueError):
                pass
        risk = state.get("initial_risk_distances") or {}
        if isinstance(risk, dict):
            self._initial_risk = {str(k): float(v) for k, v in risk.items()
                                  if isinstance(v, (int, float))}
        if self._last_processed:
            log.info("runner state recovered: last processed bar %s, counters %s",
                     self._last_processed.isoformat(), self._cumulative)

    def _risk_status(self) -> dict:
        if self.risk_manager is None:
            return {"available": False}
        try:
            status = self.risk_manager.status()
            return status if isinstance(status, dict) else {"status": str(status)}
        except Exception as exc:
            return {"available": False, "error": str(exc)}

    def _open_tickets(self) -> list[int]:
        try:
            return [int(p.ticket) for p in self.broker.positions()]
        except Exception:
            return []

    def _write_json(self, path: Path, payload: dict) -> None:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(path.suffix + ".tmp")
            tmp.write_text(json.dumps(_jsonable(payload), indent=2, default=str),
                           encoding="utf-8")
            os.replace(tmp, path)
        except OSError as exc:
            log.warning("could not write %s: %s", path, exc)

    def _persist(self, execute_demo: bool) -> None:
        self._write_json(self.state_path, {
            "last_processed_time": self._last_processed.isoformat()
            if self._last_processed else None,
            "open_tickets": self._open_tickets(),
            "initial_risk_distances": self._initial_risk,
            "risk": self._risk_status(),
            "counters": dict(self._cumulative),
            "mode": self._mode(execute_demo),
            "updated_at": utcnow().isoformat(),
        })
        try:
            account = self.broker.account_info()
            account_dict = {
                "login": account.login, "balance": account.balance,
                "equity": account.equity, "currency": account.currency,
                "server": account.server, "is_demo": account.is_demo,
            }
        except Exception as exc:
            account_dict = {"error": str(exc)}
        self._write_json(self.status_path, {
            "mode": self._mode(execute_demo),
            "account": account_dict,
            "market": {
                "symbol": getattr(self.cfg, "symbol", None),
                "last_price": self._last_price,
                "spread_points": self._last_spread,
                "bias": self._bias,
                "signal_status": self._signal_status,
                "bar_time": str(self._last_bar_time) if self._last_bar_time else None,
            },
            "bias": self._bias,
            "signal_status": self._signal_status,
            "risk": self._risk_status(),
            "open_tickets": self._open_tickets(),
            "counters": dict(self._cumulative),
            "timestamp": utcnow().isoformat(),
            "stale": False,
        })

    # ------------------------------------------------------------------
    # candle handling
    # ------------------------------------------------------------------
    @staticmethod
    def _normalize_candles(candles: Any):
        import pandas as pd

        df = candles.copy()
        if "time" not in df.columns:
            df = df.reset_index().rename(columns={"index": "time"})
        df["time"] = pd.to_datetime(df["time"], utc=True, errors="coerce")
        df = df.dropna(subset=["time"]).sort_values("time", kind="stable")
        df = df.drop_duplicates(subset="time", keep="last").reset_index(drop=True)
        return df

    def _resample(self, history, timeframe: str, minutes: int, bar_time):
        """Closed-bar resample, cached until the next bucket completes."""
        cache_key = timeframe
        cached = self._resample_cache.get(cache_key)
        # The closed frame only changes when a new bucket completes, i.e.
        # when bar_time crosses into the last minute of a bucket.
        bucket = bar_time.floor(f"{minutes}min") if hasattr(bar_time, "floor") else None
        if cached is not None and cached[0] == bucket and cached[1] <= len(history):
            # Same bucket as last computation and history only grew within
            # it: the closed bars are unchanged.
            if bar_time.minute % minutes != minutes - 1 or cached[1] == len(history):
                return cached[2]
        try:
            from ..data.historical_data import resample_candles

            frame = resample_candles(history, timeframe)
        except Exception:
            frame = self._resample_fallback(history, minutes)
        # Drop the still-forming bucket: [b, b+minutes) is closed only when
        # b + minutes <= bar_time + 1 minute (the current M1 bar is closed).
        if len(frame) and "time" in frame.columns:
            import pandas as pd

            cutoff = pd.Timestamp(bar_time) + pd.Timedelta(minutes=1 - minutes)
            frame = frame[pd.to_datetime(frame["time"], utc=True) <= cutoff]
            frame = frame.reset_index(drop=True)
        self._resample_cache[cache_key] = (bucket, len(history), frame)
        return frame

    @staticmethod
    def _resample_fallback(history, minutes: int):
        indexed = history.set_index("time")
        agg = {"open": "first", "high": "max", "low": "min", "close": "last"}
        if "tick_volume" in indexed.columns:
            agg["tick_volume"] = "sum"
        if "spread" in indexed.columns:
            agg["spread"] = "mean"
        frame = indexed.resample(f"{minutes}min", label="left",
                                 closed="left").agg(agg)
        return frame.dropna(subset=["open", "high", "low", "close"]).reset_index()

    @staticmethod
    def _atr(history, period: int = 14) -> float:
        if len(history) < 2:
            return 0.0
        tail = history.tail(period + 1)
        highs = tail["high"].astype(float)
        lows = tail["low"].astype(float)
        closes = tail["close"].astype(float)
        prev_close = closes.shift(1)
        true_range = (highs - lows).combine(
            (highs - prev_close).abs(), max).combine(
            (lows - prev_close).abs(), max)
        value = float(true_range.tail(period).mean() or 0.0)
        return value if value == value else 0.0  # NaN guard

    def _spread_points(self, bar: Any) -> float:
        broker_spread = getattr(self.broker, "spread_points", None)
        if broker_spread is not None:
            return float(broker_spread)
        raw = bar.get("spread") if hasattr(bar, "get") else None
        if raw is not None:
            try:
                value = float(raw)
                if value > 0:
                    # MT5 rates report spread in points; price-like values
                    # (< 5 for gold) are converted via the point size.
                    return value if value >= 5 else value / (self.specs.point or 0.01)
            except (TypeError, ValueError):
                pass
        return 30.0

    def _news_blocked(self, bar_time: Any) -> tuple[bool, str]:
        if self.news_filter is None:
            return False, ""
        try:
            result = self.news_filter.is_blocked(
                bar_time,
                pre_minutes=int(getattr(self.cfg, "news_pre_minutes", 30) or 30),
                post_minutes=int(getattr(self.cfg, "news_post_minutes", 30) or 30))
        except TypeError:
            try:
                result = self.news_filter.is_blocked(bar_time)
            except Exception as exc:
                log.warning("news filter error: %s", exc)
                return False, ""
        except Exception as exc:
            log.warning("news filter error: %s", exc)
            return False, ""
        if isinstance(result, (tuple, list)):
            return bool(result[0]), str(result[1]) if len(result) > 1 else ""
        return bool(result), "news blackout window active" if result else ""

    def _record_closed(self, record: dict, run: dict) -> None:
        run["closed"] += 1
        self._cumulative["closed"] += 1
        pnl = float(record.get("pnl", 0.0) or 0.0)
        log.info("position closed ticket=%s reason=%s pnl=%.2f",
                 record.get("ticket"), record.get("reason"), pnl)
        if self.risk_manager is not None and \
                hasattr(self.risk_manager, "record_trade_result"):
            try:
                equity = float(self.broker.account_info().equity)
                # when=None: risk day bookkeeping stays consistent with
                # check_new_trade/register_signal, which use wall-clock day.
                self.risk_manager.record_trade_result(pnl, equity)
            except Exception as exc:
                log.warning("record_trade_result failed: %s", exc)

    def _manage_positions(self, history, price: float, run: dict) -> None:
        if self.trade_manager is None:
            return
        try:
            positions = self.broker.positions()
        except Exception:
            return
        if not positions:
            return
        atr_value = self._atr(history)
        closed_before = len(getattr(self.broker, "closed_positions", []) or [])
        for position in positions:
            key = str(position.ticket)
            if key not in self._initial_risk:
                distance = abs(position.price_open - position.stop_loss) \
                    if position.stop_loss else 0.0
                if distance > 0:
                    self._initial_risk[key] = distance
            distance = self._initial_risk.get(key, 0.0)
            if distance <= 0:
                continue
            try:
                actions = self.trade_manager.manage(
                    position, price, atr_value, distance)
                for action in actions or []:
                    log.info("trade management: %s", action)
            except Exception as exc:
                log.warning("TradeManager.manage failed for ticket %s: %s",
                            position.ticket, exc)
        # Partial closes performed by TradeManager land in the paper
        # broker's closed list; book them with the risk manager.
        closed_records = getattr(self.broker, "closed_positions", []) or []
        for record in closed_records[closed_before:]:
            self._record_closed(dict(record), run)

    def _update_bias(self, m15, signal: Signal | None) -> None:
        if signal is not None:
            self._bias = "bullish" if signal.direction == "BUY" else "bearish"
            return
        try:
            from ..strategies.smc_strategy import market_bias

            bias = market_bias(m15, int(getattr(self.cfg, "swing_strength", 2) or 2))
            self._bias = {1: "bullish", -1: "bearish"}.get(int(bias), "neutral")
        except Exception:
            pass  # keep previous bias; never fabricate one

    # ------------------------------------------------------------------
    # core bar processing
    # ------------------------------------------------------------------
    def _process_bars(self, candles, max_iterations: int | None,
                      execute_demo: bool, run: dict) -> None:
        df = self._normalize_candles(candles)
        self.trade_manager = self._build_trade_manager(execute_demo)
        for index in range(len(df)):
            if max_iterations is not None and run["iterations"] >= max_iterations:
                break
            bar = df.iloc[index]
            bar_time = bar["time"]
            bar_dt = bar_time.to_pydatetime() if hasattr(bar_time, "to_pydatetime") \
                else _parse_time(bar_time)
            if self._last_processed is not None and bar_dt is not None \
                    and bar_dt <= self._last_processed:
                continue  # restart recovery: history only, no re-evaluation
            history = df.iloc[: index + 1]
            price = float(bar["close"])
            spread = self._spread_points(bar)
            self._last_price, self._last_spread = price, spread
            self._last_bar_time = bar_time
            run["iterations"] += 1
            self._cumulative["iterations"] += 1

            # 1) Exits first (paper SL/TP), then break-even management.
            if hasattr(self.broker, "set_price"):
                tick = self.broker.set_price(price, bar_time)
                if hasattr(self.broker, "check_exits"):
                    for record in self.broker.check_exits(tick):
                        self._record_closed(dict(record), run)
            self._manage_positions(history, price, run)

            # 2) Signal evaluation on closed M15/M5/M1 frames.
            signal: Signal | None = None
            if self.engine is not None:
                m5 = self._resample(history, "M5", 5, bar_time)
                m15 = self._resample(history, "M15", 15, bar_time)
                try:
                    signal = self.engine.evaluate(m15, m5, history,
                                                  spread_points=spread)
                except TypeError:
                    signal = self.engine.evaluate(m15, m5, history)
                except Exception as exc:
                    log.warning("signal engine error at %s: %s", bar_time, exc)
                    signal = None
                self._update_bias(m15, signal)
            if signal is None:
                reasons = getattr(self.engine, "last_rejection_reasons", []) or []
                self._signal_status = ("no signal: " + "; ".join(reasons[:2])) \
                    if reasons else "no signal"
            else:
                run["signals"] += 1
                self._cumulative["signals"] += 1
                if not getattr(signal, "symbol", None):
                    signal.symbol = getattr(self.cfg, "symbol", "XAUUSD")
                news_blocked, news_reason = self._news_blocked(bar_time)
                if news_blocked:
                    run["blocked"] += 1
                    self._cumulative["blocked"] += 1
                    self._signal_status = f"{signal.direction} blocked: {news_reason}"
                    log.info("signal blocked by news filter: %s", news_reason)
                else:
                    result: OrderResult = self.order_manager.submit_signal(
                        signal, spread, execute_demo=execute_demo)
                    if result.ok:
                        run["orders"] += 1
                        self._cumulative["orders"] += 1
                        self._signal_status = (
                            f"{signal.direction} order placed "
                            f"ticket={result.order} volume={result.volume} "
                            f"price={result.price}")
                        if result.order and signal.risk_distance > 0:
                            self._initial_risk[str(result.order)] = \
                                signal.risk_distance
                    else:
                        run["blocked"] += 1
                        self._cumulative["blocked"] += 1
                        self._signal_status = \
                            f"{signal.direction} blocked: {result.comment}"
                        log.info("signal blocked: %s", result.comment)

            self._last_processed = bar_dt
            self._persist(execute_demo)

    def _summary(self, run: dict, execute_demo: bool, **extra: Any) -> dict:
        summary = {
            "iterations": run["iterations"],
            "signals": run["signals"],
            "orders": run["orders"],
            "blocked": run["blocked"],
            "closed": run["closed"],
            "mode": self._mode(execute_demo),
            "last_processed_time": self._last_processed.isoformat()
            if self._last_processed else None,
            "open_tickets": self._open_tickets(),
            "risk": self._risk_status(),
            "cumulative": dict(self._cumulative),
        }
        try:
            account = self.broker.account_info()
            summary["balance"] = account.balance
            summary["equity"] = account.equity
            summary["currency"] = account.currency
            summary["server"] = account.server
            summary["is_demo"] = account.is_demo
        except Exception:
            pass
        if hasattr(self.broker, "realized_pnl"):
            summary["realized_pnl"] = float(self.broker.realized_pnl)
        summary.update(extra)
        return summary

    @staticmethod
    def _new_run() -> dict:
        return {"iterations": 0, "signals": 0, "orders": 0,
                "blocked": 0, "closed": 0}

    # ------------------------------------------------------------------
    # public entry points
    # ------------------------------------------------------------------
    def run_replay(self, candles_m1, max_iterations: int | None = None) -> dict:
        """Replay closed M1 candles (paper by default). Returns summary."""
        self._load_state()
        run = self._new_run()
        log.info("replay started: %d M1 candles, mode=%s, resume after %s",
                 len(candles_m1), self._mode(False), self._last_processed)
        self._process_bars(candles_m1, max_iterations,
                           execute_demo=False, run=run)
        self._persist(execute_demo=False)
        summary = self._summary(run, execute_demo=False)
        log.info("replay finished: %s", {k: summary[k] for k in
                 ("iterations", "signals", "orders", "blocked", "closed")})
        return summary

    def run_live_poll(self, poll_seconds: float = 5,
                      max_iterations: int | None = None,
                      execute_demo: bool = False,
                      count: int = 5000,
                      sleeper: Callable[[float], None] = time.sleep) -> dict:
        """Poll MT5 M1 rates and process each newly closed bar.

        ``max_iterations`` bounds the number of *polls* (None = run until
        Ctrl+C, which is handled gracefully).  Demo orders require
        ``execute_demo=True`` and a verified demo account.
        """
        if not hasattr(self.broker, "historical_rates"):
            raise ValueError(
                "run_live_poll requires an MT5 broker with historical_rates(); "
                "use run_replay(candles) for the paper broker")
        if getattr(self.cfg, "live_trading", False):
            raise ValueError("REFUSED: live_trading=True (hard-disabled).")
        self._load_state()
        run = self._new_run()
        symbol = getattr(self.cfg, "symbol", "XAUUSD")
        try:
            symbol = self.broker.detect_symbol()
        except Exception:
            pass
        polls = 0
        errors = 0
        log.info("live poll started: symbol=%s mode=%s poll=%ss",
                 symbol, self._mode(execute_demo), poll_seconds)
        try:
            while max_iterations is None or polls < max_iterations:
                polls += 1
                try:
                    candles = self.broker.historical_rates(symbol, "M1",
                                                           count=count)
                    df = self._normalize_candles(candles)
                    # Drop the still-forming last M1 bar.
                    if len(df):
                        now = datetime.now(timezone.utc)
                        last_open = df["time"].iloc[-1].to_pydatetime()
                        if last_open + timedelta(minutes=1) > now:
                            df = df.iloc[:-1]
                    before = run["iterations"]
                    if len(df):
                        self._process_bars(df, None, execute_demo, run)
                    if run["iterations"] == before:
                        # Heartbeat even when no new bar closed.
                        try:
                            tick = self.broker.live_tick(symbol)
                            self._last_price = tick.mid
                            self._last_spread = tick.spread / (self.specs.point or 0.01)
                        except Exception:
                            pass
                        self._persist(execute_demo)
                except KeyboardInterrupt:
                    raise
                except Exception as exc:
                    errors += 1
                    log.warning("live poll error (%d): %s", errors, exc)
                    self._signal_status = f"poll error: {exc}"
                    self._persist(execute_demo)
                if max_iterations is not None and polls >= max_iterations:
                    break
                sleeper(float(poll_seconds))
        except KeyboardInterrupt:
            log.info("live poll stopped by user; state persisted at %s",
                     self._last_processed)
        self._persist(execute_demo)
        return self._summary(run, execute_demo, polls=polls, errors=errors)


__all__ = ["DemoRunner"]
