import numpy as np
import pandas as pd
import pytest

from conftest import make_candles, trending_candles, utc_times
from gold_trading_system.core import BUY, Signal
from gold_trading_system.backtesting.engine import BacktestEngine
from gold_trading_system.backtesting.performance import compute_metrics, max_drawdown
from gold_trading_system.backtesting.reports import write_reports
from gold_trading_system.optimization.optimizer import robust_score, grid_search, random_search
from gold_trading_system.optimization.walk_forward import chronological_split, walk_forward_windows
from gold_trading_system.optimization.model_validation import edge_conclusion, overfit_warnings
from gold_trading_system.optimization.machine_learning import train_classifier


def test_metrics_hand_checked():
    trades = [
        {"pnl": 10.0, "rr": 2.0, "session": "london", "regime": "trend_up", "mae": -1.0, "mfe": 12.0},
        {"pnl": -5.0, "rr": -1.0, "session": "london", "regime": "range", "mae": -6.0, "mfe": 1.0},
        {"pnl": 10.0, "rr": 2.0, "session": "new_york", "regime": "trend_up", "mae": -2.0, "mfe": 11.0},
        {"pnl": -5.0, "rr": -1.0, "session": "asian", "regime": "range", "mae": -5.0, "mfe": 0.5},
    ]
    equity = pd.DataFrame({"time": utc_times("2025-01-06", 5, "1D"),
                           "equity": [1000, 1010, 1005, 1015, 1010]})
    m = compute_metrics(trades, equity, initial_balance=1000)
    assert m["total_trades"] == 4 and m["winning_trades"] == 2 and m["losing_trades"] == 2
    assert m["win_rate"] == pytest.approx(50.0)  # percent
    assert m["net_profit"] == pytest.approx(10.0)
    assert m["profit_factor"] == pytest.approx(2.0)
    assert m["expectancy"] == pytest.approx(2.5)
    assert m["max_drawdown_money"] == pytest.approx(5.0)
    assert m["by_session"]["london"]["trades"] == 2


def test_metrics_zero_trades_safe():
    m = compute_metrics([], None, initial_balance=1000)
    assert m["total_trades"] == 0 and m["net_profit"] == 0


def test_max_drawdown():
    money, pct = max_drawdown(pd.Series([100, 120, 90, 110]))
    assert money == pytest.approx(30) and pct == pytest.approx(25.0)


def _one_shot_signal(entry, sl, tp):
    state = {"done": False}
    def fn(window):
        if state["done"] or len(window) < 5:
            return None
        state["done"] = True
        return Signal(direction=BUY, entry=entry, stop_loss=sl, take_profit=tp,
                      timestamp=window.iloc[-1]["time"], strategy="test", quality=0.9)
    return fn


def test_backtest_tp_and_costs(cfg):
    cfg.commission_per_lot = 7.0
    cfg.slippage_points = 0
    closes = list(np.linspace(2650, 2650, 10)) + list(np.linspace(2650.2, 2653, 20))
    df = make_candles(closes, spread=0.30)
    engine = BacktestEngine(cfg, initial_balance=1000)
    result = engine.run_candles(df, strategy="breakout",
                                signal_fn=_one_shot_signal(2650.0, 2649.0, 2652.0))
    assert len(result.trades) == 1
    trade = result.trades[0]
    assert trade["exit_reason"] in ("take_profit", "tp", "partial_take_profit")
    assert trade["commission"] > 0
    assert trade["pnl"] < trade["gross_pnl"]  # costs deducted
    assert result.summary["total_trades"] == 1


def test_backtest_same_bar_sl_tp_conservative(cfg):
    cfg.slippage_points = 0
    closes = [2650.0] * 10 + [2650.0, 2650.0]
    df = make_candles(closes, spread=0.0, wiggle=0.01)
    # Bar after entry spans both SL (2649) and TP (2652): must assume SL first
    df.loc[df.index[6], ["open", "high", "low", "close"]] = [2650.0, 2653.0, 2648.0, 2650.0]
    engine = BacktestEngine(cfg, initial_balance=1000)
    result = engine.run_candles(df, strategy="breakout",
                                signal_fn=_one_shot_signal(2650.0, 2649.0, 2652.0))
    assert len(result.trades) == 1
    assert "stop" in result.trades[0]["exit_reason"]
    assert result.trades[0]["pnl"] < 0


def test_backtest_breakout_smoke_and_reports(cfg, tmp_path):
    df = trending_candles(3000, drift=0.01)
    engine = BacktestEngine(cfg, initial_balance=1000)
    result = engine.run_candles(df, strategy="breakout")
    assert result.summary["total_trades"] == len(result.trades)
    paths = write_reports(result, tmp_path / "report")
    for key in ("trades", "equity", "summary", "html"):
        assert key in paths
    html = (tmp_path / "report" / "report.html").read_text(encoding="utf-8")
    assert "<svg" in html and "http" not in html.split("<svg")[0].replace("http-equiv", "")


def test_backtest_tick_level(cfg):
    n = 200
    prices = 2650 + np.linspace(0, 3, n)
    ticks = pd.DataFrame({"time": utc_times("2025-01-06", n, "1s"),
                          "bid": prices, "ask": prices + 0.3, "last": prices, "volume": 1.0})
    engine = BacktestEngine(cfg, initial_balance=1000)
    result = engine.run_ticks(ticks, signal_fn=_one_shot_signal(2650.3, 2649.3, 2652.3))
    assert len(result.trades) == 1
    assert result.trades[0]["pnl"] > 0


def test_optimizer_and_walk_forward():
    assert robust_score({"total_trades": 0}) < robust_score(
        {"total_trades": 100, "profit_factor": 1.5, "expectancy": 1.0,
         "max_drawdown_pct": 5.0, "win_rate": 0.5})
    results = grid_search({"a": [1, 2], "b": [10, 20]},
                          lambda p: {"total_trades": 50, "profit_factor": 1 + p["a"] / 10,
                                     "expectancy": 1.0, "max_drawdown_pct": 5.0, "win_rate": 0.5})
    assert len(results) == 4
    assert results[0]["score"] >= results[-1]["score"]
    rnd = random_search({"x": (0.0, 1.0), "y": [1, 2, 3]},
                        lambda p: {"total_trades": 10, "profit_factor": 1.2,
                                   "expectancy": 0.5, "max_drawdown_pct": 3.0, "win_rate": 0.5},
                        n_iter=5, seed=1)
    assert len(rnd) == 5
    df = trending_candles(1000)
    train, val, test = chronological_split(df)
    assert len(train) + len(val) + len(test) == 1000
    assert train.iloc[-1]["time"] < val.iloc[0]["time"] < test.iloc[-1]["time"]
    windows = walk_forward_windows(df, n_windows=4)
    assert len(windows) == 4
    for tr, te in windows:
        assert tr.iloc[-1]["time"] < te.iloc[0]["time"]


def test_edge_conclusion_honest():
    assert "no reliable edge" in edge_conclusion(
        {"total_trades": 5, "profit_factor": 3.0, "expectancy": 10.0}).lower()
    assert "no reliable edge" in edge_conclusion(
        {"total_trades": 200, "profit_factor": 0.9, "expectancy": -1.0}).lower()
    warnings = overfit_warnings(
        {"total_trades": 100, "profit_factor": 2.5, "expectancy": 5.0},
        {"total_trades": 100, "profit_factor": 0.8, "expectancy": -1.0})
    assert warnings


def test_ml_classifier_graceful():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(300, 4)), columns=list("abcd"))
    y = (X["a"] + rng.normal(size=300) > 0).astype(int)
    result = train_classifier(X, y, seed=1)
    assert "available" in result
    if result["available"]:
        assert 0.0 <= result["test_metrics"]["accuracy"] <= 1.0


def test_backtest_enforces_max_daily_trades(cfg):
    cfg.max_daily_trades = 1
    cfg.cooldown_minutes = 0
    cfg.slippage_points = 0

    def always(window):
        if len(window) < 5:
            return None
        entry = float(window.iloc[-1]["close"])
        return Signal(direction=BUY, entry=entry, stop_loss=entry - 1,
                      take_profit=entry + 0.5,
                      timestamp=window.iloc[-1]["time"],
                      strategy="test", quality=0.9)

    df = trending_candles(600, drift=0.05)
    result = BacktestEngine(cfg, initial_balance=1000).run_candles(
        df, strategy="breakout", signal_fn=always)
    assert 1 <= len(result.trades) <= 1  # one UTC day, cap is 1/day
