from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from conftest import make_candles, trending_candles
from gold_trading_system.core import BUY, SELL, Position, Signal
from gold_trading_system.strategies.smc_strategy import (
    find_swings, market_bias, structure_events, find_fvgs, liquidity_pools,
    find_sweeps, premium_discount)
from gold_trading_system.strategies.breakout_strategy import (
    previous_candle_signal, scan_breakout_signals)
from gold_trading_system.strategies.stop_reverse import StopReverseEngine
from gold_trading_system.risk.position_sizing import calculate_position_size
from gold_trading_system.risk.emergency_stop import EmergencyStop
from gold_trading_system.risk.risk_manager import RiskManager
from gold_trading_system.execution.position_manager import (
    break_even_price, should_activate_break_even, trailing_stop_price, partial_close_volume)
from gold_trading_system.core import AccountInfo


def zigzag(up=True, n=120):
    closes = []
    price = 2600.0
    for i in range(n):
        phase = (i // 10) % 2
        step = 0.6 if phase == 0 else -0.35
        if not up:
            step = -step
        price += step
        closes.append(price)
    return make_candles(closes, wiggle=0.02)


def test_swings_and_bias_uptrend():
    df = zigzag(up=True)
    swings = find_swings(df, strength=2)
    assert any(s.kind == "high" for s in swings)
    assert any(s.kind == "low" for s in swings)
    assert market_bias(df, strength=2) == 1
    assert market_bias(zigzag(up=False), strength=2) == -1


def test_structure_events_bos():
    df = zigzag(up=True)
    events = structure_events(df, strength=2)
    assert any(e.kind == "BOS" and e.direction == BUY for e in events)


def test_fvg_detection():
    # Bullish FVG: candle3 low above candle1 high
    df = make_candles([100, 100.1, 101.5, 102.5, 102.6], wiggle=0.01)
    df.loc[2, "low"] = 101.4
    df.loc[2, "high"] = 102.6
    df.loc[3, "low"] = 102.4
    fvgs = find_fvgs(df)
    assert any(z.direction == BUY for z in fvgs)


def test_liquidity_sweep():
    closes = [100, 101, 102, 101, 100, 101, 102, 101, 100, 99, 98, 99]
    df = make_candles(closes, wiggle=0.01)
    pools = liquidity_pools(df, strength=1)
    sweeps = find_sweeps(df, pools)
    assert isinstance(sweeps, list)


def test_premium_discount():
    info = premium_discount(zigzag(up=True), strength=2)
    assert info["range_high"] > info["midpoint"] > info["range_low"]
    assert info["zone"] in ("premium", "discount", "equilibrium")


def test_breakout_signal_and_spread_filter(cfg, specs):
    df = trending_candles(120, drift=0.03)
    # Force a decisive breakout close on last bar
    df.loc[df.index[-1], "close"] = df.iloc[-2]["high"] + 0.50
    df.loc[df.index[-1], "high"] = df.iloc[-1]["close"] + 0.05
    sig = previous_candle_signal(df, cfg, specs, spread_points=30)
    assert sig is not None and sig.direction == BUY
    assert sig.stop_loss < sig.entry < sig.take_profit
    assert sig.rr >= 1.5
    blocked = previous_candle_signal(df, cfg, specs, spread_points=999)
    assert blocked is None


def test_breakout_no_lookahead(cfg, specs):
    df = trending_candles(400, drift=0.02)
    full = scan_breakout_signals(df, cfg, specs)
    prefix = scan_breakout_signals(df.iloc[:250].copy(), cfg, specs)
    full_early = [s for s in full if s.timestamp <= df.iloc[249]["time"]]
    assert [s.fingerprint() for s in prefix] == [s.fingerprint() for s in full_early]


def test_sizing_exact_and_min_lot_refusal(cfg, specs):
    # value per price unit = 100/lot; risk EUR2, distance 1.00 -> 0.02 lot
    ok = calculate_position_size(cfg, specs, entry=2650.0, stop_loss=2649.0,
                                 account_balance=1000.0)
    assert ok.ok and ok.volume == pytest.approx(0.02)
    assert ok.risk_amount <= 2.0 + 1e-9
    # distance 5.00 -> 0.004 lot < min 0.01 -> refuse (min lot would risk EUR5)
    refused = calculate_position_size(cfg, specs, entry=2650.0, stop_loss=2645.0,
                                      account_balance=1000.0)
    assert not refused.ok and "min" in refused.reason.lower()
    # lot step rounded DOWN: distance 1.30 -> raw 0.01538 -> 0.01
    stepped = calculate_position_size(cfg, specs, entry=2650.0, stop_loss=2648.70,
                                      account_balance=1000.0)
    assert stepped.ok and stepped.volume == pytest.approx(0.01)


def _signal(ts="2025-01-06 10:00"):
    return Signal(direction=BUY, entry=2650.0, stop_loss=2649.0, take_profit=2652.0,
                  timestamp=pd.Timestamp(ts, tz="UTC"), strategy="test", quality=0.8)


def test_risk_manager_blocks_and_duplicate(cfg, specs, tmp_path):
    cfg.state_dir = str(tmp_path)
    rm = RiskManager(cfg, state_dir=str(tmp_path))
    account = AccountInfo(balance=1000, equity=1000, currency="EUR",
                          server="VantageMarkets-Demo", trade_mode=0)
    ok, reasons = rm.check_new_trade(_signal(), account, specs, spread_points=30,
                                     open_positions_count=0)
    assert ok, reasons
    rm.register_signal(_signal())
    ok, reasons = rm.check_new_trade(_signal(), account, specs, spread_points=30,
                                     open_positions_count=0)
    assert not ok and any("duplicate" in r.lower() for r in reasons)
    ok, reasons = rm.check_new_trade(_signal("2025-01-06 11:00"), account, specs,
                                     spread_points=80, open_positions_count=0)
    assert not ok and any("spread" in r.lower() for r in reasons)


def test_risk_daily_loss_and_emergency_latch(cfg, specs, tmp_path):
    cfg.state_dir = str(tmp_path)
    rm = RiskManager(cfg, state_dir=str(tmp_path))
    account = AccountInfo(balance=1000, equity=1000, currency="EUR", trade_mode=0)
    rm.update_equity(1000)
    rm.record_trade_result(-20.0, equity=980)
    ok, reasons = rm.check_new_trade(_signal(), account, specs, spread_points=30,
                                     open_positions_count=0)
    assert not ok
    # Emergency latch persists across instances and never auto-resumes
    es = EmergencyStop(tmp_path / "emergency.json")
    es.trigger("test")
    assert EmergencyStop(tmp_path / "emergency.json").is_triggered()
    es.reset()
    assert not EmergencyStop(tmp_path / "emergency.json").is_triggered()


def test_break_even_trailing_partial(specs):
    pos = Position(ticket=1, symbol="XAUUSD", direction=BUY, volume=0.10,
                   price_open=2650.0, stop_loss=2649.0, take_profit=2653.0)
    assert should_activate_break_even(pos, 2651.0, initial_risk_distance=1.0, r_multiple=1.0)
    assert not should_activate_break_even(pos, 2650.5, initial_risk_distance=1.0, r_multiple=1.0)
    assert break_even_price(pos, specs, costs_points=30) == pytest.approx(2650.30)
    trail = trailing_stop_price(pos, current_price=2652.0, atr_value=0.5, multiplier=1.0)
    assert trail == pytest.approx(2651.5)
    assert partial_close_volume(0.10, 0.5, step=0.01, min_volume=0.01) == pytest.approx(0.05)


def test_stop_reverse_guards(cfg):
    engine = StopReverseEngine(cfg)
    now = datetime(2025, 1, 6, 12, 0, tzinfo=timezone.utc)
    opened = now - timedelta(hours=2)
    weak = Signal(direction=SELL, entry=2650, stop_loss=2651, take_profit=2648,
                  timestamp=now, strategy="smc", quality=0.5)
    strong = Signal(direction=SELL, entry=2650, stop_loss=2651, take_profit=2648,
                    timestamp=now, strategy="smc", quality=0.9)
    d = engine.decide(BUY, opened, now, weak, reversals_today=0, trades_today=1)
    assert d.action == "hold"
    d = engine.decide(BUY, opened, now, strong, reversals_today=0, trades_today=1)
    assert d.action == "reverse"
    d = engine.decide(BUY, opened, now, strong, reversals_today=cfg.max_reversals_per_day,
                      trades_today=1)
    assert d.action in ("hold", "close")
    # cooldown: reversed 1 minute ago
    d = engine.decide(BUY, opened, now, strong, reversals_today=1, trades_today=2,
                      last_reversal_time=now - timedelta(minutes=1))
    assert d.action != "reverse"
