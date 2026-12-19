"""MetaTrader 5 connector — DEMO accounts only, live trading hard-disabled.

Safety model (enforced here, not just in the CLI):

* ``cfg.live_trading`` must be ``False``; anything else raises
  :class:`MT5Error` before any order is even built.
* Orders are refused unless the caller passes ``execute_demo=True``
  explicitly.  The default everywhere is paper / dry-run.
* Before any order the connected account is re-read and must verify as a
  demo account (``AccountInfo.is_demo``, i.e. MT5 trade_mode 0).  A real
  account is refused unconditionally.
* ``order_check`` always runs before ``order_send``.
* A non-DONE retcode never raises; it returns ``OrderResult(ok=False)``
  with the broker comment.  Exceptions are reserved for guard violations
  and connection failures.

The ``MetaTrader5`` package is imported lazily (it only exists on Windows
with a terminal installed), so this module imports cleanly on Linux/macOS.
Tests may inject a fake module via ``MT5Connector(cfg, mt5_module=fake)``.

Credentials come only from the environment via
``config.broker_config.credentials_from_env()`` and are never logged.
"""
from __future__ import annotations

import logging
import platform
import time
from datetime import datetime, timezone
from typing import Any, Callable

from ..core import BUY, SELL, AccountInfo, OrderResult, Position, Signal, SymbolSpecs, Tick

log = logging.getLogger(__name__)

TRADE_RETCODE_DONE = 10009
TRADE_RETCODE_DONE_PARTIAL = 10010

# Standard MT5 constant values, used when the (fake or real) module does not
# expose them.  Real module attributes always win via _const().
_DEFAULT_CONSTANTS = {
    "TRADE_ACTION_DEAL": 1,
    "TRADE_ACTION_SLTP": 6,
    "ORDER_TYPE_BUY": 0,
    "ORDER_TYPE_SELL": 1,
    "ORDER_TIME_GTC": 0,
    "ORDER_FILLING_FOK": 0,
    "ORDER_FILLING_IOC": 1,
    "ORDER_FILLING_RETURN": 2,
    "POSITION_TYPE_BUY": 0,
    "POSITION_TYPE_SELL": 1,
    "COPY_TICKS_ALL": -1,
    "TIMEFRAME_M1": 1,
    "TIMEFRAME_M5": 5,
    "TIMEFRAME_M15": 15,
    "TIMEFRAME_M30": 30,
    "TIMEFRAME_H1": 16385,
    "TIMEFRAME_H4": 16388,
    "TIMEFRAME_D1": 16408,
    "TIMEFRAME_W1": 32769,
    "TIMEFRAME_MN1": 49153,
}

# SYMBOL_FILLING_* bitmask values reported in symbol_info().filling_mode.
_SYMBOL_FILLING_FOK = 1
_SYMBOL_FILLING_IOC = 2

# Gold symbol variants in preference order (after cfg.symbol / candidates).
_SYMBOL_VARIANTS = (
    "XAUUSD", "XAUUSD+", "XAUUSD.", "GOLD", "XAUUSDm", "XAUUSDc",
    "XAUUSD.r", "XAUUSDpro", "XAUUSD.std", "XAUUSDmicro", "GOLDm", "GOLD.",
)


class MT5Error(RuntimeError):
    """Guard violation or MT5 connection/terminal failure."""


def _get(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _epoch_to_dt(value: Any) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    try:
        return datetime.fromtimestamp(float(value), tz=timezone.utc)
    except (TypeError, ValueError, OSError):
        return None


class MT5Connector:
    """Thin, safety-first wrapper around the MetaTrader5 Python package."""

    def __init__(self, cfg: Any, mt5_module: Any = None) -> None:
        self.cfg = cfg
        self._mt5 = mt5_module
        self._connected = False
        self._symbol: str | None = None
        self.last_error: str | None = None

    # ------------------------------------------------------------------
    # module loading / connection
    # ------------------------------------------------------------------
    def _module(self) -> Any:
        if self._mt5 is not None:
            return self._mt5
        try:
            import MetaTrader5 as mt5  # type: ignore[import-not-found]
        except ImportError as exc:
            system = platform.system() or "this platform"
            raise MT5Error(
                "MetaTrader5 package is unavailable "
                f"(running on {system}). The MT5 Python API requires Windows "
                "with a MetaTrader 5 terminal installed and "
                "`pip install MetaTrader5`. Use paper mode "
                "(execution.paper_broker.PaperBroker) on this machine, or run "
                "the demo runner on the Windows PC with MT5."
            ) from exc
        self._mt5 = mt5
        return mt5

    def _const(self, name: str) -> int:
        mt5 = self._module()
        return int(getattr(mt5, name, _DEFAULT_CONSTANTS[name]))

    def _last_error_text(self) -> str:
        try:
            err = self._module().last_error()
        except Exception:
            return "unknown MT5 error"
        return str(err) if err else "unknown MT5 error"

    def initialize(self) -> bool:
        """Connect to the terminal. Credentials only from the environment.

        Only credential fields that are actually present are passed, so a
        terminal that is already logged in works with no env vars at all.
        """
        mt5 = self._module()
        kwargs: dict[str, Any] = {}
        try:
            from ..config.broker_config import credentials_from_env

            creds = credentials_from_env() or {}
        except Exception as exc:  # malformed env (e.g. non-integer login)
            raise MT5Error(f"invalid MT5 credentials in environment: {exc}") from exc
        if _get(creds, "login") is not None:
            kwargs["login"] = int(_get(creds, "login"))
        if _get(creds, "password"):
            kwargs["password"] = _get(creds, "password")
        if _get(creds, "server"):
            kwargs["server"] = _get(creds, "server")
        if _get(creds, "path"):
            kwargs["path"] = _get(creds, "path")
        try:
            ok = mt5.initialize(**kwargs)
        except Exception as exc:
            self._connected = False
            raise MT5Error(f"MT5 initialize failed: {exc}") from exc
        if not ok:
            self._connected = False
            self.last_error = self._last_error_text()
            raise MT5Error(
                f"MT5 initialize failed: {self.last_error}. Is the terminal "
                "running and logged in to a DEMO account?"
            )
        self._connected = True
        self.last_error = None
        # Best effort: make the configured symbol visible in Market Watch.
        try:
            if hasattr(mt5, "symbol_select"):
                mt5.symbol_select(getattr(self.cfg, "symbol", "XAUUSD"), True)
        except Exception:
            pass
        log.info("MT5 connected (demo-only mode; live trading hard-disabled)")
        return True

    def shutdown(self) -> None:
        if self._mt5 is not None:
            try:
                self._mt5.shutdown()
            except Exception:
                pass
        self._connected = False

    def __enter__(self) -> "MT5Connector":
        self.initialize()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.shutdown()

    def reconnect(self, max_attempts: int = 3, backoff: float = 1.0,
                  sleeper: Callable[[float], None] = time.sleep) -> bool:
        """Shutdown + re-initialize with exponential backoff.

        Returns True on success, False after ``max_attempts`` failures
        (the last error is kept in ``self.last_error``).  ``sleeper`` is
        injectable so tests do not actually sleep.
        """
        self.shutdown()
        delay = float(backoff)
        for attempt in range(1, max(1, int(max_attempts)) + 1):
            try:
                self.initialize()
                return True
            except MT5Error as exc:
                self.last_error = str(exc)
                log.warning("MT5 reconnect attempt %d/%d failed: %s",
                            attempt, max_attempts, exc)
                if attempt < max_attempts:
                    sleeper(delay)
                    delay *= 2
        return False

    def health(self) -> dict:
        """Connection snapshot; never raises."""
        info: dict[str, Any] = {
            "connected": False,
            "account": None,
            "server": None,
            "demo": False,
            "is_demo": False,
            "symbol": self._symbol or getattr(self.cfg, "symbol", None),
            "live_trading": False,
        }
        try:
            account = self.account_info()
        except Exception as exc:
            info["error"] = str(exc)
            return info
        info.update({
            "connected": True,
            "account": account.login,
            "server": account.server,
            "demo": account.is_demo,
            "is_demo": account.is_demo,
            "balance": account.balance,
            "equity": account.equity,
            "currency": account.currency,
        })
        return info

    # ------------------------------------------------------------------
    # account / symbol information
    # ------------------------------------------------------------------
    def account_info(self) -> AccountInfo:
        mt5 = self._module()
        raw = mt5.account_info()
        if raw is None:
            raise MT5Error(f"MT5 account_info failed: {self._last_error_text()}")
        return AccountInfo(
            login=int(_get(raw, "login", 0) or 0),
            balance=float(_get(raw, "balance", 0.0) or 0.0),
            equity=float(_get(raw, "equity", 0.0) or 0.0),
            margin=float(_get(raw, "margin", 0.0) or 0.0),
            margin_free=float(_get(raw, "margin_free", 0.0) or 0.0),
            currency=str(_get(raw, "currency", "") or getattr(self.cfg, "account_currency", "EUR")),
            leverage=int(_get(raw, "leverage", 0) or getattr(self.cfg, "leverage", 500)),
            server=str(_get(raw, "server", "") or ""),
            company=str(_get(raw, "company", "") or ""),
            trade_mode=_get(raw, "trade_mode"),
        )

    def symbol_specs(self, symbol: str | None = None) -> SymbolSpecs:
        mt5 = self._module()
        symbol = symbol or self._symbol or getattr(self.cfg, "symbol", "XAUUSD")
        raw = mt5.symbol_info(symbol)
        if raw is None:
            raise MT5Error(
                f"MT5 symbol_info({symbol!r}) failed: {self._last_error_text()}. "
                "Is the symbol visible in Market Watch?"
            )
        return SymbolSpecs(
            symbol=str(_get(raw, "name", symbol) or symbol),
            point=float(_get(raw, "point", 0.01) or 0.01),
            digits=int(_get(raw, "digits", 2) or 2),
            contract_size=float(_get(raw, "trade_contract_size", 100.0) or 100.0),
            tick_size=float(_get(raw, "trade_tick_size", _get(raw, "point", 0.01)) or 0.01),
            tick_value=float(_get(raw, "trade_tick_value", 1.0) or 1.0),
            volume_min=float(_get(raw, "volume_min", 0.01) or 0.01),
            volume_max=float(_get(raw, "volume_max", 50.0) or 50.0),
            volume_step=float(_get(raw, "volume_step", 0.01) or 0.01),
            stops_level_points=int(_get(raw, "stops_level", 0) or 0),
            freeze_level_points=int(_get(raw, "freeze_level", 0) or 0),
            filling_mode=int(_get(raw, "filling_mode", 1) or 0),
            currency_profit=str(_get(raw, "currency_profit", "USD") or "USD"),
            currency_base=str(_get(raw, "currency_base", "XAU") or "XAU"),
            currency_margin=str(_get(raw, "currency_margin", "USD") or "USD"),
        )

    def detect_symbol(self) -> str:
        """Find the broker's gold symbol, preferring ``cfg.symbol``."""
        mt5 = self._module()
        try:
            symbols = mt5.symbols_get()
        except TypeError:
            symbols = mt5.symbols_get(group="*XAU*")
        if not symbols:
            raise MT5Error(f"MT5 symbols_get returned nothing: {self._last_error_text()}")
        names = [str(_get(s, "name", s)) for s in symbols]
        by_upper = {n.upper(): n for n in names}

        preferred: list[str] = []
        cfg_symbol = getattr(self.cfg, "symbol", None)
        if cfg_symbol:
            preferred.append(str(cfg_symbol))
        for candidate in getattr(self.cfg, "symbol_candidates", None) or []:
            preferred.append(str(candidate))
        preferred.extend(_SYMBOL_VARIANTS)

        seen: set[str] = set()
        for candidate in preferred:
            key = candidate.upper()
            if key in seen:
                continue
            seen.add(key)
            if key in by_upper:
                self._symbol = by_upper[key]
                return self._symbol
        # Fallback: anything that looks like gold, shortest name first
        # (plainest variant is usually the standard contract).
        gold = [n for n in names
                if "XAUUSD" in n.upper() or n.upper().startswith("GOLD")]
        if gold:
            self._symbol = sorted(gold, key=lambda n: (len(n), n))[0]
            return self._symbol
        raise MT5Error(
            "no XAUUSD/GOLD symbol found on this broker "
            f"({len(names)} symbols scanned); set cfg.symbol explicitly"
        )

    def live_tick(self, symbol: str | None = None) -> Tick:
        mt5 = self._module()
        symbol = symbol or self._symbol or getattr(self.cfg, "symbol", "XAUUSD")
        raw = mt5.symbol_info_tick(symbol)
        if raw is None:
            raise MT5Error(
                f"MT5 symbol_info_tick({symbol!r}) failed: {self._last_error_text()}")
        return Tick(
            time=_epoch_to_dt(_get(raw, "time")),
            bid=float(_get(raw, "bid", 0.0) or 0.0),
            ask=float(_get(raw, "ask", 0.0) or 0.0),
            last=float(_get(raw, "last", 0.0) or 0.0),
            volume=float(_get(raw, "volume_real", _get(raw, "volume", 0.0)) or 0.0),
        )

    # ------------------------------------------------------------------
    # history
    # ------------------------------------------------------------------
    def _timeframe_value(self, timeframe: Any) -> int:
        if isinstance(timeframe, (int, float)) and not isinstance(timeframe, bool):
            return int(timeframe)
        name = str(timeframe).strip().upper()
        if name.isdigit():
            return int(name)
        key = f"TIMEFRAME_{name}"
        if key not in _DEFAULT_CONSTANTS:
            raise MT5Error(f"unknown timeframe {timeframe!r} (use e.g. 'M1', 'M5', 'M15', 'H1')")
        return self._const(key)

    def historical_rates(self, symbol: str, timeframe: Any = "M1",
                         count: int = 5000):
        """Closed+forming candles as a DataFrame with UTC ``time`` column."""
        import pandas as pd

        mt5 = self._module()
        # MT5 rejects very large single requests ("Terminal: Invalid
        # params" observed at count=100000), so page backwards in chunks.
        total = max(int(count), 0)
        chunks = []
        pos = 0
        while pos < total:
            take = min(40000, total - pos)
            rates = mt5.copy_rates_from_pos(
                symbol, self._timeframe_value(timeframe), pos, take)
            if rates is None:
                raise MT5Error(
                    f"MT5 copy_rates_from_pos({symbol!r}) failed: "
                    f"{self._last_error_text()}")
            if len(rates) == 0:
                break
            chunks.append(rates)
            pos += len(rates)
            if len(rates) < take:
                break
        columns = ["time", "open", "high", "low", "close",
                   "tick_volume", "spread", "real_volume"]
        if not chunks:
            return pd.DataFrame(columns=columns)
        df = pd.concat([pd.DataFrame(c) for c in chunks], ignore_index=True)
        if df.empty:
            return pd.DataFrame(columns=columns)
        # Structured arrays / namedtuples may yield integer columns.
        if not any(isinstance(c, str) for c in df.columns) and len(df.columns) <= len(columns):
            df.columns = columns[: len(df.columns)]
        if "time" in df.columns:
            df["time"] = pd.to_datetime(df["time"], unit="s", utc=True, errors="coerce")
        for col in columns:
            if col not in df.columns:
                df[col] = 0
        # MT5 reports candle spread in POINTS (e.g. 21); the rest of the
        # system uses price units (e.g. 0.21). Convert here, at the source,
        # otherwise the backtest spread filter sees 2100 points and
        # refuses every entry.
        try:
            point = float(self.symbol_specs(symbol).point)
        except Exception:
            point = 0.01
        if point > 0:
            df["spread"] = df["spread"].astype(float) * point
        df = (df[columns].drop_duplicates(subset=["time"])
              .sort_values("time").reset_index(drop=True))
        return df

    def historical_ticks(self, symbol: str, start: Any, end: Any):
        """Ticks between ``start`` and ``end`` as a DataFrame (UTC times)."""
        import pandas as pd

        mt5 = self._module()
        ticks = mt5.copy_ticks_range(
            symbol, start, end, self._const("COPY_TICKS_ALL"))
        columns = ["time", "bid", "ask", "last", "volume", "flags"]
        if ticks is None:
            raise MT5Error(
                f"MT5 copy_ticks_range({symbol!r}) failed: {self._last_error_text()}")
        df = pd.DataFrame(ticks)
        if df.empty:
            return pd.DataFrame(columns=columns)
        if "time_msc" in df.columns:
            df["time"] = pd.to_datetime(df["time_msc"], unit="ms", utc=True, errors="coerce")
        elif "time" in df.columns:
            df["time"] = pd.to_datetime(df["time"], unit="s", utc=True, errors="coerce")
        for col in columns:
            if col not in df.columns:
                df[col] = 0
        return df[columns].sort_values("time").reset_index(drop=True)

    # ------------------------------------------------------------------
    # positions / orders
    # ------------------------------------------------------------------
    def positions(self, magic: int | None = None) -> list[Position]:
        mt5 = self._module()
        try:
            raw_positions = mt5.positions_get()
        except TypeError:
            raw_positions = mt5.positions_get(
                symbol=self._symbol or getattr(self.cfg, "symbol", "XAUUSD"))
        result: list[Position] = []
        for raw in raw_positions or []:
            pos_magic = int(_get(raw, "magic", 0) or 0)
            if magic is not None and pos_magic != int(magic):
                continue
            pos_type = _get(raw, "type", 0)
            direction = BUY if int(pos_type or 0) == self._const("POSITION_TYPE_BUY") else SELL
            result.append(Position(
                ticket=int(_get(raw, "ticket", 0) or 0),
                symbol=str(_get(raw, "symbol", "") or ""),
                direction=direction,
                volume=float(_get(raw, "volume", 0.0) or 0.0),
                price_open=float(_get(raw, "price_open", 0.0) or 0.0),
                stop_loss=float(_get(raw, "sl", 0.0) or 0.0),
                take_profit=float(_get(raw, "tp", 0.0) or 0.0),
                profit=float(_get(raw, "profit", 0.0) or 0.0),
                swap=float(_get(raw, "swap", 0.0) or 0.0),
                commission=float(_get(raw, "commission", 0.0) or 0.0),
                magic=pos_magic,
                comment=str(_get(raw, "comment", "") or ""),
                time_open=_epoch_to_dt(_get(raw, "time")),
            ))
        return result

    def order_check(self, request: dict) -> dict:
        """Run MT5 order_check; returns a plain dict with an ``ok`` flag."""
        mt5 = self._module()
        raw = mt5.order_check(request)
        if raw is None:
            return {"ok": False, "retcode": -1,
                    "comment": f"order_check failed: {self._last_error_text()}"}
        if isinstance(raw, dict):
            result = dict(raw)
        elif hasattr(raw, "_asdict"):
            result = dict(raw._asdict())
        else:
            result = {k: v for k, v in vars(raw).items() if not k.startswith("_")}
        retcode = result.get("retcode", 0)
        result["retcode"] = int(retcode or 0)
        result["ok"] = result["retcode"] == 0
        result.setdefault("comment", "")
        return result

    # ------------------------------------------------------------------
    # safety guards + order plumbing
    # ------------------------------------------------------------------
    def _enforce_demo_guards(self, execute_demo: bool) -> AccountInfo:
        if getattr(self.cfg, "live_trading", False):
            raise MT5Error(
                "REFUSED: live_trading=True. Live trading is hard-disabled "
                "in this system; only verified demo accounts may trade.")
        if not execute_demo:
            raise MT5Error(
                "REFUSED: execute_demo=False (default paper/dry-run). "
                "Pass execute_demo=True explicitly to place a DEMO order.")
        account = self.account_info()
        if not account.is_demo:
            raise MT5Error(
                f"REFUSED: connected account {account.login} on "
                f"{account.server!r} is NOT a demo account "
                f"(trade_mode={account.trade_mode}). No order was sent.")
        return account

    def _filling_mode(self, symbol: str) -> int:
        """Pick ORDER_FILLING_* from the symbol's filling-mode bitmask."""
        try:
            mask = int(self.symbol_specs(symbol).filling_mode or 0)
        except Exception:
            mask = 0
        if mask & _SYMBOL_FILLING_IOC:
            return self._const("ORDER_FILLING_IOC")
        if mask & _SYMBOL_FILLING_FOK:
            return self._const("ORDER_FILLING_FOK")
        return self._const("ORDER_FILLING_RETURN")

    def _send_checked(self, request: dict) -> OrderResult:
        """order_check first, then order_send; retcodes never raise."""
        mt5 = self._module()
        check = self.order_check(request)
        if not check.get("ok", False):
            return OrderResult(
                ok=False, retcode=int(check.get("retcode", -1) or -1),
                volume=float(request.get("volume", 0.0) or 0.0),
                price=float(request.get("price", 0.0) or 0.0),
                comment=f"order_check failed: {check.get('comment') or check}",
                request=dict(request))
        try:
            raw = mt5.order_send(request)
        except Exception as exc:
            raise MT5Error(f"MT5 order_send connection failure: {exc}") from exc
        if raw is None:
            return OrderResult(
                ok=False, retcode=-1,
                volume=float(request.get("volume", 0.0) or 0.0),
                price=float(request.get("price", 0.0) or 0.0),
                comment=f"order_send returned None: {self._last_error_text()}",
                request=dict(request))
        retcode = int(_get(raw, "retcode", 0) or 0)
        return OrderResult(
            ok=retcode in (TRADE_RETCODE_DONE, TRADE_RETCODE_DONE_PARTIAL),
            retcode=retcode,
            order=int(_get(raw, "order", 0) or 0),
            deal=int(_get(raw, "deal", 0) or 0),
            volume=float(_get(raw, "volume", request.get("volume", 0.0)) or 0.0),
            price=float(_get(raw, "price", request.get("price", 0.0)) or 0.0),
            comment=str(_get(raw, "comment", "") or ""),
            request=dict(request))

    def send_market_order(self, signal: Signal, volume: float,
                          execute_demo: bool = False) -> OrderResult:
        """Market order on a verified DEMO account only (see module docs)."""
        self._enforce_demo_guards(execute_demo)
        if volume is None or float(volume) <= 0:
            return OrderResult(ok=False, comment=f"invalid volume {volume!r}")
        symbol = getattr(signal, "symbol", None) or self._symbol \
            or getattr(self.cfg, "symbol", "XAUUSD")
        direction = str(getattr(signal, "direction", "")).upper()
        if direction not in (BUY, SELL):
            return OrderResult(ok=False, comment=f"invalid direction {direction!r}")
        tick = self.live_tick(symbol)
        price = tick.ask if direction == BUY else tick.bid
        request = {
            "action": self._const("TRADE_ACTION_DEAL"),
            "symbol": symbol,
            "volume": float(volume),
            "type": self._const("ORDER_TYPE_BUY" if direction == BUY else "ORDER_TYPE_SELL"),
            "price": float(price),
            "sl": float(getattr(signal, "stop_loss", 0.0) or 0.0),
            "tp": float(getattr(signal, "take_profit", 0.0) or 0.0),
            "deviation": int(getattr(self.cfg, "max_deviation_points", 20) or 0),
            "magic": int(getattr(self.cfg, "magic_number", 0) or 0),
            "comment": "GTS demo",
            "type_time": self._const("ORDER_TIME_GTC"),
            "type_filling": self._filling_mode(symbol),
        }
        result = self._send_checked(request)
        log.info("demo market order %s %s vol=%s -> ok=%s retcode=%s %s",
                 direction, symbol, volume, result.ok, result.retcode, result.comment)
        return result

    def modify_position(self, ticket: int, sl: float | None = None,
                        tp: float | None = None, stop_loss: float | None = None,
                        take_profit: float | None = None) -> OrderResult:
        """Modify SL/TP (omitted values keep current ones; ``stop_loss`` /
        ``take_profit`` aliases accepted for TradeManager).
        Demo account verified; live trading refused."""
        if getattr(self.cfg, "live_trading", False):
            raise MT5Error("REFUSED: live_trading=True (hard-disabled).")
        account = self.account_info()
        if not account.is_demo:
            raise MT5Error(
                f"REFUSED: account on {account.server!r} is not demo; "
                "position modification refused.")
        position = next((p for p in self.positions() if p.ticket == int(ticket)), None)
        if position is None:
            return OrderResult(ok=False, comment=f"position {ticket} not found")
        new_sl = stop_loss if stop_loss is not None else sl
        new_tp = take_profit if take_profit is not None else tp
        request = {
            "action": self._const("TRADE_ACTION_SLTP"),
            "position": int(ticket),
            "symbol": position.symbol,
            "sl": float(position.stop_loss if new_sl is None else new_sl),
            "tp": float(position.take_profit if new_tp is None else new_tp),
            "magic": int(getattr(self.cfg, "magic_number", 0) or 0),
            "comment": "GTS demo",
        }
        return self._send_checked(request)

    def close_position(self, position: Position | int | dict,
                       volume: float | None = None,
                       execute_demo: bool = False) -> OrderResult:
        """Close (part of) a position with an opposite deal. Demo only."""
        self._enforce_demo_guards(execute_demo)
        ticket = int(_get(position, "ticket", position) or 0)
        symbol = _get(position, "symbol") or self._symbol \
            or getattr(self.cfg, "symbol", "XAUUSD")
        direction = str(_get(position, "direction", "") or "").upper()
        pos_volume = _get(position, "volume")
        if direction not in (BUY, SELL) or pos_volume is None:
            found = next((p for p in self.positions() if p.ticket == ticket), None)
            if found is None:
                return OrderResult(ok=False, comment=f"position {ticket} not found")
            symbol, direction, pos_volume = found.symbol, found.direction, found.volume
        close_volume = float(volume) if volume is not None else float(pos_volume)
        if close_volume <= 0:
            return OrderResult(ok=False, comment=f"invalid close volume {close_volume}")
        tick = self.live_tick(symbol)
        # Closing a BUY sells at bid; closing a SELL buys at ask.
        price = tick.bid if direction == BUY else tick.ask
        order_type = "ORDER_TYPE_SELL" if direction == BUY else "ORDER_TYPE_BUY"
        request = {
            "action": self._const("TRADE_ACTION_DEAL"),
            "position": ticket,
            "symbol": symbol,
            "volume": close_volume,
            "type": self._const(order_type),
            "price": float(price),
            "deviation": int(getattr(self.cfg, "max_deviation_points", 20) or 0),
            "magic": int(getattr(self.cfg, "magic_number", 0) or 0),
            "comment": "GTS demo",
            "type_time": self._const("ORDER_TIME_GTC"),
            "type_filling": self._filling_mode(symbol),
        }
        return self._send_checked(request)


__all__ = ["MT5Connector", "MT5Error", "TRADE_RETCODE_DONE"]
