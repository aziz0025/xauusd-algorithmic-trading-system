"""Paper broker — simulated fills only.  This class can NEVER place a
real (or demo-terminal) order; it is the default execution mode.

It mirrors the subset of the :class:`~.mt5_connector.MT5Connector`
interface that the order manager / demo runner need, so strategies can be
replayed against candle data with realistic spread, slippage and
commission before anything touches a demo terminal.

Conventions
-----------
* ``set_price(price)`` sets the current *mid* price; bid/ask are derived
  from ``spread_points`` and the symbol point size.
* Market fills are adverse: BUY fills at ask + slippage, SELL at
  bid - slippage (``cfg.slippage_points``).
* Closing realizes P/L minus ``cfg.commission_per_lot * volume``.
* ``check_exits(tick)`` closes positions whose SL/TP the tick's bid/ask
  touched (SL wins if both are touched by the same tick — conservative).
"""
from __future__ import annotations

import logging
import math
from dataclasses import replace
from typing import Any

from ..core import BUY, SELL, AccountInfo, OrderResult, Position, Signal, SymbolSpecs, Tick, sign, utcnow

log = logging.getLogger(__name__)


class PaperBroker:
    """In-memory simulated broker. No network, no terminal, no real orders."""

    is_paper = True

    def __init__(self, cfg: Any = None, specs: SymbolSpecs | None = None,
                 balance: float = 1000.0, spread_points: float = 30) -> None:
        self.cfg = cfg
        symbol = getattr(cfg, "symbol", "XAUUSD") or "XAUUSD"
        self._specs = specs or SymbolSpecs(symbol=symbol)
        self._balance = float(balance)
        self.initial_balance = float(balance)
        self.spread_points = float(spread_points)
        self._positions: dict[int, Position] = {}
        self._next_ticket = 100001
        self._price: float | None = None
        self._price_time: Any = None
        self.realized_pnl = 0.0
        self.closed_positions: list[dict] = []

    # ------------------------------------------------------------------
    # account / market state
    # ------------------------------------------------------------------
    @property
    def balance(self) -> float:
        return self._balance

    @property
    def equity(self) -> float:
        return self._balance + sum(p.profit for p in self.positions())

    def initialize(self) -> bool:
        return True

    def shutdown(self) -> None:
        return None

    def health(self) -> dict:
        account = self.account_info()
        return {"connected": True, "account": account.login,
                "server": account.server, "demo": True, "is_demo": True,
                "paper": True, "balance": account.balance,
                "equity": account.equity, "currency": account.currency,
                "symbol": self._specs.symbol, "live_trading": False}

    def account_info(self) -> AccountInfo:
        equity = self.equity
        return AccountInfo(
            login=999001,
            balance=self._balance,
            equity=equity,
            margin=0.0,
            margin_free=equity,
            currency=str(getattr(self.cfg, "account_currency", "EUR") or "EUR"),
            leverage=int(getattr(self.cfg, "leverage", 500) or 500),
            server="Paper-Demo",
            company="Paper Broker (simulated — no real orders)",
            trade_mode=0,  # demo
        )

    def symbol_specs(self, symbol: str | None = None) -> SymbolSpecs:
        if symbol and symbol != self._specs.symbol:
            return replace(self._specs, symbol=symbol)
        return replace(self._specs)

    def detect_symbol(self) -> str:
        return self._specs.symbol

    def set_price(self, price: float, time: Any = None) -> Tick:
        """Set the current mid price and return the derived tick."""
        self._price = float(price)
        self._price_time = time if time is not None else utcnow()
        return self.live_tick()

    def live_tick(self, symbol: str | None = None) -> Tick:
        if self._price is None:
            raise ValueError(
                "PaperBroker has no price yet: call set_price(price) first "
                "(the demo runner does this from each candle close).")
        half_spread = self.spread_points * self._specs.point / 2.0
        return Tick(time=self._price_time, bid=self._price - half_spread,
                    ask=self._price + half_spread, last=self._price)

    def order_check(self, request: dict) -> dict:
        return {"ok": True, "retcode": 0,
                "comment": "Paper broker: simulated check ok (no real order)"}

    # ------------------------------------------------------------------
    # P/L helpers
    # ------------------------------------------------------------------
    def _exit_price(self, position: Position, tick: Tick) -> float:
        return tick.bid if position.direction == BUY else tick.ask

    def _pnl(self, position: Position, exit_price: float, volume: float) -> float:
        conversion = float(getattr(self.cfg, "conversion_rate", 1.0) or 1.0)
        value = self._specs.value_per_price_unit(conversion)
        return sign(position.direction) * (exit_price - position.price_open) * value * volume

    def _refresh_profits(self) -> None:
        if self._price is None:
            return
        tick = self.live_tick()
        for position in self._positions.values():
            position.profit = self._pnl(position, self._exit_price(position, tick),
                                         position.volume)

    # ------------------------------------------------------------------
    # trading (simulated)
    # ------------------------------------------------------------------
    def send_market_order(self, signal: Signal, volume: float,
                          execute_demo: bool = False) -> OrderResult:
        """Simulate a market fill. ``execute_demo`` is accepted for
        interface parity and ignored — paper fills are always simulated."""
        if getattr(self.cfg, "live_trading", False):
            raise ValueError(
                "REFUSED: live_trading=True. Live trading is hard-disabled; "
                "paper broker only simulates fills.")
        direction = str(getattr(signal, "direction", "")).upper()
        if direction not in (BUY, SELL):
            return OrderResult(ok=False, comment=f"invalid direction {direction!r}")
        volume = float(volume or 0.0)
        if volume < self._specs.volume_min:
            return OrderResult(
                ok=False, volume=volume,
                comment=f"volume {volume} below minimum {self._specs.volume_min}")
        volume = min(volume, self._specs.volume_max)
        step = self._specs.volume_step or 0.01
        volume = round(math.floor(volume / step + 1e-9) * step, 8)
        if self._price is None:
            entry = float(getattr(signal, "entry", 0.0) or 0.0)
            if entry <= 0:
                return OrderResult(ok=False, comment="paper broker has no price set")
            self.set_price(entry, getattr(signal, "timestamp", None))
        tick = self.live_tick()
        slippage = float(getattr(self.cfg, "slippage_points", 0) or 0) * self._specs.point
        fill = tick.ask + slippage if direction == BUY else tick.bid - slippage
        ticket = self._next_ticket
        self._next_ticket += 1
        position = Position(
            ticket=ticket,
            symbol=getattr(signal, "symbol", None) or self._specs.symbol,
            direction=direction,
            volume=volume,
            price_open=fill,
            stop_loss=float(getattr(signal, "stop_loss", 0.0) or 0.0),
            take_profit=float(getattr(signal, "take_profit", 0.0) or 0.0),
            magic=int(getattr(self.cfg, "magic_number", 0) or 0),
            comment="GTS paper",
            time_open=tick.time,
        )
        self._positions[ticket] = position
        log.info("paper fill %s %s vol=%s @ %.5f (simulated, no real order)",
                 direction, position.symbol, volume, fill)
        return OrderResult(
            ok=True, retcode=10009, order=ticket, deal=ticket,
            volume=volume, price=fill,
            comment="Paper fill (simulated, no real order)",
            request={"action": "paper_market", "symbol": position.symbol,
                     "direction": direction, "volume": volume, "price": fill,
                     "sl": position.stop_loss, "tp": position.take_profit,
                     "magic": position.magic, "comment": "GTS paper"})

    def positions(self, magic: int | None = None) -> list[Position]:
        self._refresh_profits()
        return [replace(p) for p in self._positions.values()
                if magic is None or p.magic == int(magic)]

    def modify_position(self, ticket: int, sl: float | None = None,
                        tp: float | None = None, stop_loss: float | None = None,
                        take_profit: float | None = None) -> OrderResult:
        """Modify SL/TP; omitted values keep the position's current ones.
        ``stop_loss``/``take_profit`` are accepted as aliases (TradeManager)."""
        position = self._positions.get(int(ticket))
        if position is None:
            return OrderResult(ok=False, comment=f"position {ticket} not found")
        new_sl = stop_loss if stop_loss is not None else sl
        new_tp = take_profit if take_profit is not None else tp
        if new_sl is not None:
            position.stop_loss = float(new_sl)
        if new_tp is not None:
            position.take_profit = float(new_tp)
        return OrderResult(ok=True, retcode=10009, order=int(ticket),
                           volume=position.volume, price=position.price_open,
                           comment="Paper position modified (simulated)")

    def close_position(self, position: Position | int | dict,
                       volume: float | None = None,
                       execute_demo: bool = False,
                       price: float | None = None,
                       reason: str = "manual") -> OrderResult:
        """Close (part of) a simulated position, realizing P/L - commission."""
        ticket = int(position.get("ticket") if isinstance(position, dict)
                     else getattr(position, "ticket", position) or 0)
        pos = self._positions.get(ticket)
        if pos is None:
            return OrderResult(ok=False, comment=f"position {ticket} not found")
        close_volume = float(volume) if volume is not None else pos.volume
        close_volume = min(close_volume, pos.volume)
        if close_volume <= 0:
            return OrderResult(ok=False, comment=f"invalid close volume {close_volume}")
        if price is not None:
            exit_price = float(price)
        else:
            if self._price is None:
                return OrderResult(ok=False, comment="paper broker has no price set")
            tick = self.live_tick()
            slippage = float(getattr(self.cfg, "slippage_points", 0) or 0) * self._specs.point
            exit_price = (tick.bid - slippage if pos.direction == BUY
                          else tick.ask + slippage)
        gross = self._pnl(pos, exit_price, close_volume)
        commission = float(getattr(self.cfg, "commission_per_lot", 0.0) or 0.0) * close_volume
        net = gross - commission
        self._balance += net
        self.realized_pnl += net
        record = {
            "ticket": ticket, "symbol": pos.symbol, "direction": pos.direction,
            "volume": close_volume, "price_open": pos.price_open,
            "price_close": exit_price, "pnl": net, "gross_pnl": gross,
            "commission": commission, "reason": reason,
            "time_open": str(pos.time_open), "time_close": str(self._price_time),
            "paper": True,
        }
        self.closed_positions.append(record)
        if close_volume >= pos.volume - 1e-12:
            del self._positions[ticket]
        else:
            pos.volume = round(pos.volume - close_volume, 8)
        log.info("paper close ticket=%s vol=%s @ %.5f pnl=%.2f (%s, simulated)",
                 ticket, close_volume, exit_price, net, reason)
        return OrderResult(
            ok=True, retcode=10009, order=ticket, deal=ticket,
            volume=close_volume, price=exit_price,
            comment=f"Paper close pnl={net:.2f} (simulated, no real order)",
            request=dict(record))

    def check_exits(self, tick: Tick | float) -> list[dict]:
        """Close positions whose SL/TP this tick touched; return records."""
        if isinstance(tick, (int, float)):
            tick = self.set_price(float(tick))
        else:
            self._price = tick.mid
            self._price_time = tick.time
        closed: list[dict] = []
        for position in list(self._positions.values()):
            sl, tp = position.stop_loss, position.take_profit
            exit_price: float | None = None
            reason = ""
            if position.direction == BUY:
                if sl and tick.bid <= sl:
                    exit_price, reason = sl, "stop_loss"
                elif tp and tick.bid >= tp:
                    exit_price, reason = tp, "take_profit"
            else:
                if sl and tick.ask >= sl:
                    exit_price, reason = sl, "stop_loss"
                elif tp and tick.ask <= tp:
                    exit_price, reason = tp, "take_profit"
            if exit_price is not None:
                result = self.close_position(position.ticket, price=exit_price,
                                             reason=reason)
                if result.ok:
                    closed.append(dict(result.request))
        self._refresh_profits()
        return closed


__all__ = ["PaperBroker"]
