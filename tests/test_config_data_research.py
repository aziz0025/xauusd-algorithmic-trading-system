import numpy as np
import pandas as pd
import pytest

from conftest import make_candles, trending_candles
from gold_trading_system.config.settings import AppConfig, load_config, points_to_price, price_to_points
from gold_trading_system.data.historical_data import resample_candles, ticks_to_candles, merge_candles
from gold_trading_system.data.ingestion import load_candles, load_ticks
from gold_trading_system.data.storage import save_frame, load_frame, append_frame
from gold_trading_system.data.validation import validate_candles, validate_ticks
from gold_trading_system.research.market_analysis import atr, ema, rsi, macd, adx, add_indicators
from gold_trading_system.research.regime_detection import classify_regimes, current_regime
from gold_trading_system.research.statistical_analysis import session_of, statistical_summary
from gold_trading_system.research.news_filter import NewsFilter


def test_config_defaults_exact():
    c = AppConfig()
    assert c.risk_per_trade_eur == 2.0
    assert c.max_daily_loss_eur == 20.0
    assert c.max_drawdown_eur == 30.0
    assert c.max_spread_points == 50
    assert c.entry_buffer_points == 10
    assert c.max_deviation_points == 20
    assert c.break_even_r == 1.0
    assert c.live_trading is False
    assert c.server == "VantageMarkets-Demo"
    assert c.account_currency == "EUR" and c.leverage == 500


def test_live_trading_hard_refused():
    with pytest.raises(ValueError):
        AppConfig(live_trading=True).validate()


def test_config_env_override(monkeypatch):
    monkeypatch.setenv("GTS_RISK_PER_TRADE_EUR", "3.5")
    monkeypatch.setenv("GTS_MAX_SPREAD_POINTS", "40")
    c = load_config(None)
    assert c.risk_per_trade_eur == 3.5 and c.max_spread_points == 40


def test_points_conversion():
    assert points_to_price(50, 0.01) == pytest.approx(0.50)
    assert price_to_points(0.50, 0.01) == pytest.approx(50)


def test_ema_hand_value():
    s = pd.Series([1.0, 2.0, 3.0, 4.0])
    out = ema(s, 3)  # alpha=0.5, seeded at first value (pandas adjust=False)
    assert out.iloc[-1] == pytest.approx(3.125)


def test_rsi_rising_is_100():
    df = make_candles(np.arange(100.0, 140.0))
    assert rsi(df["close"], 14).iloc[-1] == pytest.approx(100.0)


def test_atr_constant_range():
    n = 40
    df = pd.DataFrame({"time": pd.date_range("2025-01-06", periods=n, freq="1min", tz="UTC"),
                       "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0,
                       "tick_volume": 1})
    assert atr(df, 14).iloc[-1] == pytest.approx(2.0)


def test_macd_adx_and_add_indicators():
    df = trending_candles(300)
    out = add_indicators(df)
    for col in ("atr_14", "rsi_14", "adx_14", "macd"):
        assert col in out.columns
    assert out["rsi_14"].dropna().between(0, 100).all()
    assert out["adx_14"].dropna().between(0, 100).all()


def test_regime_labels():
    df = trending_candles(400, drift=0.05)
    regimes = classify_regimes(add_indicators(df))
    assert set(regimes.dropna().unique()) <= {
        "trend_up", "trend_down", "range", "high_volatility", "low_volatility", "breakout"}
    assert isinstance(current_regime(add_indicators(df)), str)


def test_sessions_dst():
    # July: London BST (UTC+1), New York EDT (UTC-4). 13:00 UTC = 14:00 London, 09:00 NY -> overlap
    assert session_of(pd.Timestamp("2025-07-01 13:00", tz="UTC")) == "london_new_york_overlap"
    # January: 02:00 UTC is Asian hours, London/NY closed
    assert session_of(pd.Timestamp("2025-01-06 02:00", tz="UTC")) == "asian"
    # January 10:00 UTC = 10:00 London, 05:00 NY -> London only
    assert session_of(pd.Timestamp("2025-01-06 10:00", tz="UTC")) == "london"


def test_validate_candles_detects_problems():
    df = trending_candles(50)
    assert validate_candles(df)["ok"]
    bad = pd.concat([df, df.iloc[[10]]], ignore_index=True)
    bad.loc[5, "high"] = bad.loc[5, "low"] - 1  # invalid OHLC
    report = validate_candles(bad)
    assert not report["ok"]
    assert report["duplicates"] >= 1
    assert report["invalid_ohlc"] >= 1


def test_validate_ticks_bid_ask():
    ticks = pd.DataFrame({"time": pd.date_range("2025-01-06", periods=3, freq="1s", tz="UTC"),
                          "bid": [100.0, 100.1, 101.0], "ask": [100.3, 100.4, 100.5],
                          "last": 0.0, "volume": 1.0})
    report = validate_ticks(ticks)
    assert not report["ok"] and report["bid_gt_ask"] == 1


def test_resample_and_ticks_to_candles():
    df = trending_candles(60)
    m5 = resample_candles(df, "M5")
    assert len(m5) == 12
    assert m5.iloc[0]["open"] == df.iloc[0]["open"]
    assert m5.iloc[0]["close"] == df.iloc[4]["close"]
    ticks = pd.DataFrame({"time": pd.date_range("2025-01-06", periods=120, freq="1s", tz="UTC"),
                          "bid": 100.0, "ask": 100.3, "last": 100.1, "volume": 1.0})
    candles = ticks_to_candles(ticks, "M1")
    assert len(candles) == 2
    assert candles.iloc[0]["close"] == pytest.approx(100.15, abs=0.2)


def test_csv_roundtrip_and_append_dedupe(tmp_path):
    df = trending_candles(30)
    path = tmp_path / "candles.csv"
    df.to_csv(path, index=False)
    loaded = load_candles(path)
    assert len(loaded) == 30
    assert str(loaded["time"].dtype).find("UTC") >= 0 or loaded["time"].dt.tz is not None
    out = tmp_path / "store.csv"
    save_frame(df, out)
    append_frame(out, df.iloc[20:])  # overlapping -> deduped
    assert len(load_frame(out)) == 30
    merged = merge_candles(df.iloc[:20], df.iloc[15:])
    assert len(merged) == 30


def test_statistical_summary():
    summary = statistical_summary(trending_candles(200))
    assert summary["rows"] == 200


def test_news_filter_unavailable_then_active(tmp_path):
    nf = NewsFilter()
    assert not nf.available
    assert "unavailable" in nf.status().lower()
    blocked, _ = nf.is_blocked(pd.Timestamp("2025-01-06 13:30", tz="UTC"))
    assert blocked is False  # unavailable must not pretend to block
    path = tmp_path / "calendar.csv"
    path.write_text("time,currency,event,impact\n2025-01-06 13:30:00+00:00,USD,Nonfarm Payrolls,high\n")
    nf2 = NewsFilter.from_csv(path)
    assert nf2.available
    blocked, reason = nf2.is_blocked(pd.Timestamp("2025-01-06 13:20", tz="UTC"),
                                     pre_minutes=30, post_minutes=30)
    assert blocked and reason
    blocked, _ = nf2.is_blocked(pd.Timestamp("2025-01-06 10:00", tz="UTC"),
                                pre_minutes=30, post_minutes=30)
    assert not blocked
