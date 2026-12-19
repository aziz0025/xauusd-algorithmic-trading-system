# Phase 1 — Audit of the Existing Project

Audited project: `xauusd-smartmoney-bot` (the previous Python bot, ~2,900
lines including tests). It was **not modified or deleted**. This new system
(`xauusd-algorithmic-trading-system`) is a separate repository that preserves
its sound ideas and fixes its weaknesses. Nothing here connects to
FinJournal OS.

## 1. Existing architecture

```
xauusd-smartmoney-bot/
  main.py            CLI: download / train / backtest / run [--paper]
  backtest.py, train.py   thin entry wrappers
  bot/
    config.py        BotConfig dataclass + live-trading confirmation lock
    data.py          CSV load/normalise, resample, MT5 history download/cache
    smc.py           ATR/EMA/RSI, swings, BOS/CHOCH, liquidity pools, sweeps,
                     FVG, order blocks, premium/discount, killzones, setup gen
    features.py      ML features, HTF bias series, triple-barrier labels
    ml.py            dataset build, walk-forward folds, model training, prob filter
    backtest.py      bar backtest with costs, metrics, report writer
    sizing.py        SymbolSpecs, position size, PnL
    mt5_client.py    guarded MetaTrader5 wrapper (Windows-only import)
    paper.py         paper broker
    trader.py        live/demo loop with layered safety checks
    heartbeat.py     heartbeat client to an external web app
  tests/             6 test files (~490 lines): sizing/config, SMC, backtest/ML,
                     heartbeat, trader
  *.bat              install / backtest / train / run-demo / run-paper
  config.example.json, requirements.txt
```

## 2. Strategy implementation (existing)

M15-entry SMC setup generation with higher-timeframe bias votes, liquidity
sweep + displacement + order-block/FVG confluence scoring (0–100), killzone
and news-blackout windows, partial close at 1R and break-even at 1R.
Strengths: explicit swing/structure functions, score threshold, min RR.
Weaknesses: single entry timeframe (no true M15→M5→M1 cascade), no
previous-candle breakout strategy, no stop-and-reverse module, setup logic
concentrated in one 510-line module.

## 3. Historical data (existing)

CSV cache + MT5 download of rates, resampling. Weaknesses: no tick-data
pipeline, no chunked processing for millions of records, no data-quality
report (gaps/duplicates/OHLC consistency), no Parquet storage, timezone
handling limited to killzone config.

## 4. Backtesting (existing)

Bar-level engine with spread/slippage-style costs, metrics and report.
Weaknesses: no tick-level simulation, no bid/ask execution model, no
commission/swap accounting, no execution delay, intrabar SL/TP ordering not
documented as conservative, no session/regime breakdown, no MAE/MFE.

## 5. Risk management (existing)

Percent-of-balance sizing (0.5%), daily loss limit in percent, max trades/day,
cooldown after loss, spread cap, kill-switch file, demo-account refusal.
Weaknesses vs the master prompt: risk was percent-based, not the required
fixed €2/€20/€30; no independent persisted risk state, no drawdown-from-peak
kill-switch, no duplicate-order registry, no emergency latch with explicit
reset, min-lot-over-budget refusal existed in trader but not as a tested
sizing contract.

## 6. MT5 integration (existing)

Guarded import, account info with demo detection via `trade_mode`, history
download. Weaknesses: symbol variant detection, order_check-before-send,
filling-mode selection, reconnect/backoff and retcode handling were thinner
than required; live mode was possible with a confirmation phrase — the new
system removes live trading entirely (hard-disabled).

## 7. Tests (existing)

Reasonable unit coverage of sizing/config/SMC/trader safety. Missing: data
validation, session/DST, news filter, metrics hand-checks, same-bar SL/TP
rule, restart recovery, fake-MT5 failure modes, no-look-ahead proof.

## 8. Bugs / weaknesses / risks found

1. **External coupling:** heartbeat to a web app with a token field in
   `config.example.json`. Removed: this system is standalone, no tokens.
2. **Live mode reachable** via confirmation phrase. Removed: hard-disabled.
3. Percent risk instead of fixed-euro risk budget.
4. No tick pipeline, data-quality reporting, or chunked ingestion.
5. Backtest cost model incomplete (commission/swap/delay/bid-ask).
6. No previous-candle breakout, stop-and-reverse, news-calendar module,
   dashboard, optimization/walk-forward reporting, or overfit diagnostics
   as first-class modules.
7. ML filter could be enabled by default config (`use_ml_filter: true`)
   before statistical validation; new system treats ML as optional research
   that must beat baselines out-of-sample.

## 9. What was preserved

Closed-candle SMC definitions (swings, BOS/CHOCH, pools, sweeps, FVG, order
blocks, premium/discount), demo-account verification, paper broker concept,
min-lot refusal, break-even/partial at 1R, Windows .bat workflow, pytest.

## 10. Roadmap executed in this repository

Phase 1 audit (this file) → data engine → research/indicators/regimes/
sessions → SMC + breakout + MTF signal engine + stop-and-reverse →
candle/tick backtesting with full costs → optimization/walk-forward/ML
research → independent euro risk management → MT5 demo connector + paper
broker → demo runner with restart recovery → dashboard → tests.
Remaining phases require the user's PC and real data: real-history
validation, out-of-sample/walk-forward on real XAUUSD data, and a
statistically meaningful Vantage demo sample. See `SPEC_COMPLIANCE.md`.

## 11. Files created

See the repository tree in `README.md` §4 and the section-by-section map in
`docs/SPEC_COMPLIANCE.md`. The old project remains untouched.
