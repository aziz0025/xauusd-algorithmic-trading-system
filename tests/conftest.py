import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gold_trading_system.config.settings import AppConfig
from gold_trading_system.core import SymbolSpecs


@pytest.fixture
def cfg():
    return AppConfig()


@pytest.fixture
def specs():
    # Typical XAUUSD: point 0.01, contract 100 oz, tick value $1 per 0.01 per lot
    return SymbolSpecs(symbol="XAUUSD", point=0.01, digits=2, contract_size=100.0,
                       tick_size=0.01, tick_value=1.0, volume_min=0.01,
                       volume_max=50.0, volume_step=0.01)


def utc_times(start, periods, freq="1min"):
    """UTC timestamps without pd.date_range (native crash on some Windows
    pandas/Python combinations in _generate_range)."""
    step = {"1s": 1, "1min": 60, "5min": 300, "15min": 900,
            "1h": 3600, "1D": 86400}[freq]
    base = pd.Timestamp(start, tz="UTC")
    return pd.DatetimeIndex(base + pd.to_timedelta(np.arange(periods) * step, unit="s"))


def make_candles(closes, start="2025-01-06", freq="1min", spread=0.30, wiggle=0.05):
    closes = np.asarray(closes, dtype=float)
    opens = np.concatenate([[closes[0]], closes[:-1]])
    times = utc_times(start, len(closes), freq)
    return pd.DataFrame({
        "time": times, "open": opens,
        "high": np.maximum(opens, closes) + wiggle,
        "low": np.minimum(opens, closes) - wiggle,
        "close": closes, "tick_volume": 100, "spread": spread,
    })


def trending_candles(n=600, drift=0.02, seed=7, start_price=2650.0, freq="1min"):
    rng = np.random.default_rng(seed)
    closes = start_price + np.cumsum(drift + rng.normal(0, 0.08, n))
    return make_candles(closes, freq=freq)
