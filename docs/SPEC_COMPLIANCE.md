# Spec Compliance — Master Development Prompt §1–§23

Status key: **Implemented** (code + tests), **Implemented-offline**
(code + mock/synthetic tests; needs real data or MT5 terminal to verify),
**Pending verification** (cannot be proven in this build environment).
Nothing in this project is claimed production-ready or profitable.

| § | Requirement | Implementation | Status |
|---|-------------|----------------|--------|
| 1 | Research-driven XAUUSD platform, capital preservation first | Whole repo; risk-first defaults; honest edge conclusion | Implemented |
| 2 | Audit existing project first, preserve working parts | `docs/AUDIT.md`; old project untouched | Implemented |
| 3 | Data engine: ticks+candles M1–D1, chunked, validation, Parquet, UTC/DST, incremental | `data/ingestion.py`, `historical_data.py`, `tick_processor.py`, `validation.py`, `storage.py` | Implemented-offline (millions-of-rows perf depends on user's real files) |
| 4 | Research: ATR/ADX/RSI/MACD/MA/stdev/hist-vol/momentum, regimes, MAE/MFE | `research/market_analysis.py`, `regime_detection.py`, `statistical_analysis.py` | Implemented |
| 5 | MTF SMC: M15 bias, M5 structure/sweep/displacement, M1 confirmation, explicit math, no look-ahead | `strategies/smc_strategy.py`, `signal_engine.py` | Implemented (edge unproven) |
| 6 | Stop & Reverse with cooldown/chop/daily caps | `strategies/stop_reverse.py`, backtest + runner integration | Implemented |
| 7 | Previous-candle breakout, configurable, independent + combined | `strategies/breakout_strategy.py` | Implemented |
| 8 | Backtesting: tick+candle, bid/ask, spread, slippage, commission, swap, delay, partial, BE, full metrics, reports | `backtesting/engine.py`, `execution_simulator.py`, `performance.py`, `reports.py` | Implemented (synthetic smoke only so far) |
| 9 | Optimization/ML: grid/random, walk-forward, OOS, leakage guards, baseline, "no edge" conclusion | `optimization/optimizer.py`, `walk_forward.py`, `machine_learning.py`, `model_validation.py`, `research/feature_engineering.py` | Implemented-offline (sklearn/optuna optional) |
| 10 | Independent risk: €2/€20/€30, 50pt spread, 10pt buffer, 20pt deviation, BE 1R, live DISABLED, emergency latch | `config/settings.py`, `risk/position_sizing.py`, `risk/risk_manager.py`, `risk/emergency_stop.py` | Implemented |
| 11 | Trade management: BE/trailing/partial/dynamic, logged+validated | `execution/position_manager.py` | Implemented-offline |
| 12 | Session analysis Asian/London/NY/overlap with DST | `research/statistical_analysis.py`, backtest by-session metrics | Implemented |
| 13 | Economic calendar filter, honest unavailable status | `research/news_filter.py` (CSV input) | Implemented-offline (needs user's calendar CSV) |
| 14 | MT5 integration: Vantage demo profile, symbol detection, order_check, filling, retcodes, reconnect | `execution/mt5_connector.py`, `order_manager.py`, `paper_broker.py` | Implemented-offline (fake-module tests; real terminal pending) |
| 15 | Demo-only validation phase, live disabled, execution-quality measurement | `execution/demo_runner.py`, CLI guards, status heartbeat | Pending verification (needs demo sample on user's PC) |
| 16 | Dashboard: account/performance/market/risk, stale/unavailable honesty | `monitoring/dashboard.py` | Implemented |
| 17 | Modular architecture as specified | `gold_trading_system/{config,data,research,strategies,backtesting,optimization,risk,execution,monitoring}` + `main.py` | Implemented |
| 18 | pytest: indicators, SMC, sizing, risk, costs, sessions, fake MT5, restart, config | `tests/` | Implemented |
| 19 | Security/reliability: env credentials, JSON logging, persisted state, recovery | `monitoring/logger.py`, `alerts.py`, runner/risk state files, `.env.example`, `.gitignore` | Implemented |
| 20 | Phases 1–10 in order, no skipped claims | Audit → build → tests; phases 3/6/9/10 need real data/demo | Partially pending verification |
| 21 | Acceptance criteria | See below | **Not yet met** |
| 22 | Strict rules: no fabricated data/results, no martingale/grid, no live orders | Synthetic data labelled; no such logic; live hard-disabled | Implemented |
| 23 | First task: audit deliverables | `docs/AUDIT.md` (architecture, strategy, data, backtest, risk, MT5, tests, weaknesses, roadmap, files) | Implemented |

## §21 Acceptance criteria — honest status

1. Historical data validated — **pending** (tooling ready; needs real download).
2. Backtesting reproducible — implemented (seed + config snapshot in reports).
3. Transaction costs included — implemented.
4. Out-of-sample results — **pending real data** (tooling ready).
5. Walk-forward completed — **pending real data** (tooling ready).
6. Overfitting investigated — tooling ready; conclusion pending real data.
7. Risk management tests pass — implemented (see test suite).
8. MT5 Demo execution verified — **pending** (user's Windows PC + terminal).
9. Emergency shutdown works — implemented + tested offline.
10. Demo performance statistically evaluated — **pending** demo sample.
11. Critical defects resolved — none known in offline tests; real-terminal
    defects can only surface in phase 9.
12. Technical documentation — README + these docs.

**Conclusion:** the software platform is built and offline-tested. It is not
production-ready and no profitability is claimed. Next steps on the user's
PC: install → tests → download real demo history → validate → backtest →
optimize/walk-forward → paper replay → MT5 demo dry-run → demo orders →
evaluate a large demo sample before any further decision.
