# XAUUSD Algorithmic Trading System

A professional, research-driven Python system for Gold (XAUUSD): historical
data engineering, quantitative market research, multi-timeframe Smart Money
Concepts + Previous-Candle Breakout strategies, realistic backtesting
(candle and tick level, spread/slippage/commission/swap), optimization with
out-of-sample and walk-forward validation, independent risk management,
MetaTrader 5 **demo** execution, and a local monitoring dashboard.

> **Safety first — read this.**
> * **Live trading is hard-disabled.** Setting `live_trading: true` is refused.
> * The default mode is **paper/dry-run**: running the program places no orders.
> * MT5 demo orders require **both** `--mt5-demo` and `--execute-demo`, and the
>   connected account must verify as a demo account first.
> * Initial risk configuration: **€2 risk per trade, €20 max daily loss,
>   €30 max drawdown**, 50-point max spread, break-even at 1R.
> * **No profit is promised.** A profitable backtest does not guarantee future
>   results. This system is **not production-ready** until it passes the
>   acceptance criteria in `docs/SPEC_COMPLIANCE.md` on real data and a
>   statistically meaningful demo sample.

---

## 1. Windows quick start (step by step)

You need: Windows 10/11, Python 3.11 or 3.12 (64-bit, from python.org —
tick "Add python.exe to PATH"), and MetaTrader 5 (only for the demo phase).

1. Download this repository (GitHub → **Code → Download ZIP**) and unzip it,
   e.g. to `C:\xauusd-algorithmic-trading-system`.
2. Double-click **`install.bat`** — creates `.venv` and installs packages.
3. Double-click **`run-tests.bat`** — all tests should pass.
4. Double-click **`run-backtest.bat`** — runs a backtest on a clearly labelled
   **synthetic** sample (smoke test only) and opens the report folder path.
   The report is `reports\synthetic-smoke\report.html`.
5. Double-click **`run-demo-dryrun.bat`** — paper dry-run replay. No orders.
6. Double-click **`run-dashboard.bat`** — builds and opens the dashboard.

Manual equivalent (Command Prompt inside the project folder):

```bat
py -3 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt pytest
python -m pytest -q
python main.py --help
```

For MT5 demo work also install the optional packages (Windows only):

```bat
pip install -r requirements-optional.txt
```

## 2. Configuration

Copy `config.example.json` to `config.json` and edit values (risk, spread,
sessions...). `config.json` is git-ignored. Environment variables prefixed
`GTS_` override the file, e.g. `GTS_RISK_PER_TRADE_EUR=2`.

Broker credentials are **never** stored in code or config. Normally you log
in to your **VantageMarkets-Demo** account inside the MT5 terminal itself and
the program attaches to that terminal. If needed, `.env.example` lists the
optional `MT5_LOGIN / MT5_PASSWORD / MT5_SERVER / MT5_PATH` environment
variables — set them in your shell, never commit them.

Default broker profile: Vantage Markets, Standard STP, server
`VantageMarkets-Demo`, EUR account, leverage 1:500, symbol `XAUUSD`
(the connector detects broker variants such as `XAUUSD+` or `GOLD`).

**Points vs pips:** all spread/buffer/deviation settings are in broker
**points** (for typical XAUUSD, point = 0.01, so 50 points = $0.50). The code
converts through the symbol's actual `point` size — never assume.

## 3. Workflow (do not skip phases)

```bat
:: 0) Audit + acceptance status
python main.py audit

:: 1) Download real history from your MT5 DEMO terminal (terminal open + logged in)
python main.py download-history --timeframe M1 --count 200000 --out data\xauusd_m1.csv

:: 2) Validate the data before trusting it
python main.py validate-data --input data\xauusd_m1.csv

:: 3) Research: regimes, sessions, statistics
python main.py research --input data\xauusd_m1.csv

:: 4) Backtest each strategy (reports in the --out folder)
python main.py backtest --input data\xauusd_m1.csv --strategy breakout --out reports\breakout
python main.py backtest --input data\xauusd_m1.csv --strategy smc --out reports\smc
python main.py backtest --input data\xauusd_m1.csv --strategy combined --out reports\combined

:: 5) Optimization with train/validation/out-of-sample split + walk-forward
python main.py optimize --input data\xauusd_m1.csv --strategy breakout
python main.py walk-forward --input data\xauusd_m1.csv --strategy breakout --windows 4

:: 6) Paper dry-run replay (no orders)
python main.py demo --input data\xauusd_m1.csv --max-iterations 2000

:: 7) MT5 demo dry-run (connected, still no orders)
python main.py demo --mt5-demo

:: 8) MT5 demo WITH demo orders (only after validation above)
python main.py demo --mt5-demo --execute-demo

:: Dashboard / status / emergency reset
python main.py dashboard --summary reports\breakout\summary.json --out reports\dashboard.html
python main.py status
python main.py reset-emergency
```

Performance note: breakout backtests run at roughly 1,000 M1 bars/second;
SMC/combined are slower (multi-timeframe analysis per bar) — start with a
few weeks of M1 data or M5 input, then scale up.

If out-of-sample results show no reliable edge, the tools say so plainly.
Do not increase risk to compensate for losses; there is no martingale or
grid logic anywhere in this system.

## 4. Architecture

```
gold_trading_system/
  config/        typed settings, risk & broker config, env overrides
  data/          ingestion (chunked CSV/Parquet), validation, storage, ticks
  research/      indicators, regimes, sessions (DST), statistics, news filter
  strategies/    SMC, previous-candle breakout, MTF signal engine, stop&reverse
  backtesting/   candle + tick engines, cost model, metrics, HTML/CSV reports
  optimization/  grid/random search, walk-forward, ML research, overfit checks
  risk/          position sizing, independent risk manager, emergency latch
  execution/     MT5 connector, paper broker, order/position managers, demo runner
  monitoring/    structured logging, alerts, dashboard
main.py          CLI (audit/validate-data/download-history/backtest/optimize/
                 walk-forward/research/demo/dashboard/status/reset-emergency)
tests/           pytest suite (no test can place an order)
docs/            AUDIT.md (existing project), SPEC_COMPLIANCE.md (section map)
examples/        synthetic smoke-test data generator (labelled synthetic)
```

Key design rules: closed candles only, no look-ahead bias, explicit
mathematical definitions for every SMC concept, costs (spread, slippage,
commission, swap) always included, risk module independent of strategy,
emergency stop latches and never auto-resumes, state persisted for restart
recovery without duplicate signals.

## 5. Risk management summary

* Position size from actual contract specs (tick value/size, lot step rounded
  **down**). If even the minimum lot risks more than the €2 budget, the trade
  is **refused** — common on gold with wide stops.
* Daily-loss (€20) and drawdown (€30) kill-switches, spread filter (50 pts),
  max open positions, max daily trades, duplicate-signal prevention,
  stale-data and connection checks, optional news blackout windows.
* Break-even at 1R (cost-adjusted), optional trailing stop and partial TP.
* Stop & Reverse only on a genuine opposite signal with quality threshold,
  cooldown and chop protection.

## 6. Data notes

* Tick data, **tick volume** (number of price updates) and real traded volume
  are different things; broker tick volume is not exchange volume.
* Large files are processed in chunks; Parquet storage via PyArrow with CSV
  fallback. Timestamps are normalized to UTC; sessions use exchange-local
  time with DST (`zoneinfo`).
* The economic-calendar filter needs your own CSV
  (`time,currency,event,impact`). Without it, status honestly reports
  "unavailable" instead of pretending to protect you.

## 7. Documentation

* `docs/AUDIT.md` — audit of the previous bot and what was preserved.
* `docs/SPEC_COMPLIANCE.md` — every master-prompt section mapped to files,
  implementation status, and what still needs real-data/demo verification.
