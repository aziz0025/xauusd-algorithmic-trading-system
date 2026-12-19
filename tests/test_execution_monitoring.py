from types import SimpleNamespace

import pandas as pd
import pytest

from conftest import trending_candles
from gold_trading_system.core import BUY, Signal
from gold_trading_system.execution.paper_broker import PaperBroker
from gold_trading_system.execution.mt5_connector import MT5Connector, MT5Error
from gold_trading_system.execution.demo_runner import DemoRunner
from gold_trading_system.risk.risk_manager import RiskManager
from gold_trading_system.monitoring.dashboard import generate_dashboard


def _signal(price=2650.0):
    return Signal(direction=BUY, entry=price, stop_loss=price - 1, take_profit=price + 2,
                  timestamp=pd.Timestamp("2025-01-06 10:00", tz="UTC"),
                  strategy="test", quality=0.9)


def test_paper_broker_fill_and_close(cfg):
    broker = PaperBroker(cfg, balance=1000.0, spread_points=30)
    broker.set_price(2650.0, pd.Timestamp("2025-01-06 10:00", tz="UTC"))
    result = broker.send_market_order(_signal(), volume=0.02)
    assert result.ok
    positions = broker.positions()
    assert len(positions) == 1
    assert positions[0].price_open > 2650.0  # buy at ask (spread applied)
    broker.set_price(2652.0, pd.Timestamp("2025-01-06 11:00", tz="UTC"))
    close = broker.close_position(positions[0])
    assert close.ok
    assert broker.positions() == []
    assert broker.account_info().balance > 1000.0
    assert broker.account_info().is_demo


def _fake_mt5(trade_mode=0, retcode=10009):
    account = SimpleNamespace(login=123, balance=1000.0, equity=1000.0, margin=0.0,
                              margin_free=1000.0, currency="EUR", leverage=500,
                              server="VantageMarkets-Demo" if trade_mode == 0 else "VantageMarkets-Live",
                              company="Vantage", trade_mode=trade_mode)
    symbol = SimpleNamespace(name="XAUUSD", point=0.01, digits=2, trade_contract_size=100.0,
                             trade_tick_size=0.01, trade_tick_value=1.0, volume_min=0.01,
                             volume_max=50.0, volume_step=0.01, trade_stops_level=0,
                             trade_freeze_level=0, filling_mode=3,
                             currency_profit="USD", currency_base="XAU", currency_margin="USD")
    tick = SimpleNamespace(time=1736157600, bid=2649.85, ask=2650.15, last=2650.0, volume=1)
    fake = SimpleNamespace(
        initialize=lambda **kw: True, shutdown=lambda: None,
        account_info=lambda: account, symbol_info=lambda s: symbol,
        symbols_get=lambda: [symbol], symbol_info_tick=lambda s: tick,
        positions_get=lambda **kw: [],
        order_check=lambda req: SimpleNamespace(retcode=0, comment="ok"),
        order_send=lambda req: SimpleNamespace(retcode=retcode, order=111, deal=222,
                                               volume=req.get("volume", 0), price=2650.15,
                                               comment="done" if retcode == 10009 else "rejected"),
        last_error=lambda: (1, "fake error"),
        TIMEFRAME_M1=1, TIMEFRAME_M5=5, TIMEFRAME_M15=15, TIMEFRAME_M30=30,
        TIMEFRAME_H1=16385, TIMEFRAME_H4=16388, TIMEFRAME_D1=16408,
        ORDER_TYPE_BUY=0, ORDER_TYPE_SELL=1, TRADE_ACTION_DEAL=1, TRADE_ACTION_SLTP=6,
        ORDER_FILLING_FOK=0, ORDER_FILLING_IOC=1, ORDER_FILLING_RETURN=2,
        TRADE_RETCODE_DONE=10009,
    )
    return fake


def test_mt5_demo_guard_blocks_real_account(cfg):
    connector = MT5Connector(cfg, mt5_module=_fake_mt5(trade_mode=2))
    connector.initialize()
    assert not connector.account_info().is_demo
    with pytest.raises((MT5Error, PermissionError, RuntimeError)):
        connector.send_market_order(_signal(), volume=0.02, execute_demo=True)


def test_mt5_demo_order_requires_flag_and_handles_retcode(cfg):
    connector = MT5Connector(cfg, mt5_module=_fake_mt5(trade_mode=0))
    connector.initialize()
    assert connector.detect_symbol() == "XAUUSD"
    with pytest.raises((MT5Error, PermissionError, RuntimeError)):
        connector.send_market_order(_signal(), volume=0.02, execute_demo=False)
    ok = connector.send_market_order(_signal(), volume=0.02, execute_demo=True)
    assert ok.ok and ok.order == 111
    bad = MT5Connector(cfg, mt5_module=_fake_mt5(trade_mode=0, retcode=10016))
    bad.initialize()
    rejected = bad.send_market_order(_signal(), volume=0.02, execute_demo=True)
    assert not rejected.ok  # retcode error reported, not raised


def test_mt5_connection_failure(cfg):
    fake = _fake_mt5()
    fake.initialize = lambda **kw: False
    connector = MT5Connector(cfg, mt5_module=fake)
    with pytest.raises(MT5Error):
        connector.initialize()


def test_dashboard_unavailable_and_stale(tmp_path):
    out = generate_dashboard(None, None, tmp_path / "dash.html")
    html = out.read_text(encoding="utf-8")
    assert "unavailable" in html.lower()
    stale = {"timestamp": "2020-01-01T00:00:00+00:00", "mode": "paper",
             "account": {"balance": 1000, "equity": 1000, "currency": "EUR"}}
    out2 = generate_dashboard(stale, None, tmp_path / "dash2.html")
    assert "stale" in out2.read_text(encoding="utf-8").lower()


def test_demo_runner_replay_and_restart_no_duplicates(cfg, tmp_path):
    cfg.state_dir = str(tmp_path)
    df = trending_candles(800, drift=0.01)
    broker = PaperBroker(cfg, balance=1000.0)
    runner = DemoRunner(cfg, broker, risk_manager=RiskManager(cfg, state_dir=str(tmp_path)),
                        status_path=tmp_path / "status.json",
                        state_path=tmp_path / "runner_state.json")
    summary = runner.run_replay(df, max_iterations=400)
    assert summary["iterations"] == 400
    assert (tmp_path / "status.json").exists()
    # Restart: same data replayed must skip already-processed bars
    broker2 = PaperBroker(cfg, balance=1000.0)
    runner2 = DemoRunner(cfg, broker2, risk_manager=RiskManager(cfg, state_dir=str(tmp_path)),
                         status_path=tmp_path / "status.json",
                         state_path=tmp_path / "runner_state.json")
    summary2 = runner2.run_replay(df.iloc[:400].copy(), max_iterations=400)
    assert summary2["orders"] == 0


def test_historical_rates_spread_points_converted_and_chunked(cfg):
    # MT5 candle spread is in points (21); system schema is price units.
    calls = []

    def copy_rates(symbol, timeframe, pos, count):
        calls.append((pos, count))
        rows = []
        for i in range(count):
            t = 1736157600 - (pos + i) * 60
            rows.append((t, 2650.0, 2651.0, 2649.0, 2650.5, 100, 21, 0))
        return rows

    fake = _fake_mt5()
    fake.copy_rates_from_pos = copy_rates
    conn = MT5Connector(cfg, mt5_module=fake)
    df = conn.historical_rates("XAUUSD", "M1", count=45000)
    assert len(df) == 45000
    assert calls == [(0, 40000), (40000, 5000)]
    assert df["spread"].iloc[0] == pytest.approx(0.21)
    assert df["time"].is_monotonic_increasing
