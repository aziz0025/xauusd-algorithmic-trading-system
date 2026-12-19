"""Generate a tiny SYNTHETIC M1 sample for smoke-testing only.

This is NOT market data and backtest results on it mean nothing about
profitability. It only proves the pipeline runs end to end after download.
Real research requires real historical data downloaded from your broker.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd

def generate(path: str | Path | None = None, bars: int = 6000, seed: int = 42) -> Path:
    rng = np.random.default_rng(seed)
    base = pd.Timestamp("2025-01-06", tz="UTC")
    times = pd.DatetimeIndex(base + pd.to_timedelta(np.arange(bars) * 60, unit="s"))
    # Regime-switching random walk: trend up, range, trend down, range...
    drift = np.zeros(bars)
    for start in range(0, bars, 1000):
        drift[start:start+1000] = [0.012, 0.0, -0.012, 0.004, -0.004, 0.0][(start//1000) % 6]
    steps = drift + rng.normal(0, 0.09, bars)
    close = 2650.0 + np.cumsum(steps)
    open_ = np.concatenate([[2650.0], close[:-1]])
    spread = rng.uniform(0.20, 0.45, bars)
    high = np.maximum(open_, close) + rng.uniform(0.01, 0.12, bars)
    low = np.minimum(open_, close) - rng.uniform(0.01, 0.12, bars)
    df = pd.DataFrame({
        "time": times, "open": open_.round(2), "high": high.round(2),
        "low": low.round(2), "close": close.round(2),
        "tick_volume": rng.integers(20, 400, bars), "spread": spread.round(2),
    })
    out = Path(path) if path else Path(__file__).with_name("synthetic_sample_m1.csv")
    df.to_csv(out, index=False)
    return out

if __name__ == "__main__":
    p = generate()
    print(f"SYNTHETIC sample written: {p} (smoke test only, not market data)")
