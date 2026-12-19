#!/usr/bin/env python3
"""XAUUSD Algorithmic Trading System — command line interface.

Safety model
------------
* Live trading is HARD-DISABLED (config live_trading=true is refused).
* `demo` defaults to paper/dry-run replay: it can never place an order.
* Real MT5 demo orders require BOTH --mt5-demo and --execute-demo, and the
  connected account must verify as a demo account before any order.
* Broker credentials come only from environment variables (see .env.example);
  normally you simply log in inside the MT5 terminal itself.

Examples
--------
    python main.py audit
    python main.py validate-data --input data/xauusd_m1.csv
    python main.py backtest --input data/xauusd_m1.csv --strategy breakout --out reports/run1
    python main.py demo --input examples/synthetic_sample_m1.csv --max-iterations 300
    python main.py dashboard --out reports/dashboard.html
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _jsonable(obj):
    import math
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    if hasattr(obj, "item"):
        return _jsonable(obj.item())
    return obj


def _print_json(obj) -> None:
    print(json.dumps(_jsonable(obj), indent=2, default=str))


def _cfg(args):
    from gold_trading_system.config.settings import load_config
    return load_config(getattr(args, "config", None))


def cmd_audit(args) -> int:
    print("Existing-project audit : docs/AUDIT.md")
    print("Spec compliance map    : docs/SPEC_COMPLIANCE.md")
    print("Acceptance status      : NOT production-ready. Real-data validation,")
    print("                         out-of-sample/walk-forward on real data and a")
    print("                         statistically meaningful MT5 demo sample are")
    print("                         still pending (see docs/SPEC_COMPLIANCE.md).")
    cfg = _cfg(args)
    print(f"Config OK: symbol={cfg.symbol} server={cfg.server} "
          f"risk/trade=EUR {cfg.risk_per_trade_eur} daily-loss=EUR {cfg.max_daily_loss_eur} "
          f"max-drawdown=EUR {cfg.max_drawdown_eur} live_trading={cfg.live_trading}")
    return 0


def cmd_validate_data(args) -> int:
    from gold_trading_system.data.ingestion import load_candles, load_ticks
    from gold_trading_system.data.validation import validate_candles, validate_ticks
    if args.kind == "ticks":
        df = load_ticks(args.input)
        report = validate_ticks(df)
    else:
        df = load_candles(args.input)
        report = validate_candles(df)
    _print_json(report)
    return 0 if report.get("ok") else 2


def cmd_download_history(args) -> int:
    cfg = _cfg(args)
    from gold_trading_system.execution.mt5_connector import MT5Connector, MT5Error
    from gold_trading_system.data.storage import save_frame
    connector = MT5Connector(cfg)
    try:
        connector.initialize()
        account = connector.account_info()
        if not account.is_demo:
            print(f"REFUSED: connected account on {account.server!r} is not a demo account.")
            return 3
        symbol = args.symbol or connector.detect_symbol()
        if args.ticks:
            import pandas as pd
            end = pd.Timestamp.now(tz="UTC")
            start = end - pd.Timedelta(days=args.days)
            df = connector.historical_ticks(symbol, start, end)
        else:
            df = connector.historical_rates(symbol, args.timeframe, count=args.count)
        out = save_frame(df, args.out)
        print(f"Downloaded {len(df)} rows for {symbol} -> {out}")
        return 0
    except MT5Error as exc:
        print(f"MT5 error: {exc}")
        return 3
    finally:
        try:
            connector.shutdown()
        except Exception:
            pass


def _run_backtest(cfg, df, strategy, balance):
    from gold_trading_system.backtesting.engine import BacktestEngine
    engine = BacktestEngine(cfg, initial_balance=balance)
    return engine.run_candles(df, strategy=strategy)


def cmd_backtest(args) -> int:
    cfg = _cfg(args)
    from gold_trading_system.data.ingestion import load_candles
    from gold_trading_system.backtesting.reports import write_reports
    df = load_candles(args.input)
    result = _run_backtest(cfg, df, args.strategy, args.balance)
    paths = write_reports(result, args.out)
    _print_json(result.summary)
    print("Reports:", {k: str(v) for k, v in paths.items()})
    if "synthetic" in str(args.input).lower():
        print("NOTE: synthetic input — smoke test only, not market results.")
    return 0


def cmd_optimize(args) -> int:
    cfg = _cfg(args)
    from gold_trading_system.data.ingestion import load_candles
    from gold_trading_system.optimization.optimizer import grid_search, random_search
    from gold_trading_system.optimization.walk_forward import chronological_split
    from gold_trading_system.optimization.model_validation import edge_conclusion, overfit_warnings
    df = load_candles(args.input)
    train, val, test = chronological_split(df)

    def evaluate(params, frame):
        c = copy.deepcopy(cfg)
        for key, value in params.items():
            if hasattr(c, key):
                setattr(c, key, value)
        return _run_backtest(c, frame, args.strategy, args.balance).summary

    grid = {"entry_buffer_points": [5, 10, 20], "min_rr": [1.5, 2.0, 2.5]}
    results = grid_search(grid, lambda p: evaluate(p, train))
    _print_json({"train_results_ranked": results[:5]})
    if not results:
        print("No parameter set produced trades on the training segment.")
        return 2
    best = results[0]["params"] if "params" in results[0] else results[0].get("parameters", {})
    val_summary = evaluate(best, val)
    test_summary = evaluate(best, test)
    _print_json({
        "best_params_from_train": best,
        "validation_summary": val_summary,
        "out_of_sample_test_summary": test_summary,
        "overfit_warnings": overfit_warnings(results[0].get("summary", {}), test_summary, results),
        "edge_conclusion": edge_conclusion(test_summary),
    })
    return 0


def cmd_walk_forward(args) -> int:
    cfg = _cfg(args)
    from gold_trading_system.data.ingestion import load_candles
    from gold_trading_system.optimization.walk_forward import run_walk_forward
    from gold_trading_system.optimization.model_validation import edge_conclusion
    df = load_candles(args.input)

    def evaluate(train_frame, test_frame):
        return (_run_backtest(cfg, train_frame, args.strategy, args.balance).summary,
                _run_backtest(cfg, test_frame, args.strategy, args.balance).summary)

    report = run_walk_forward(df, evaluate, n_windows=args.windows)
    _print_json(report)
    agg = dict(report.get("aggregate") or {})
    agg.setdefault("expectancy", agg.get("mean_expectancy"))
    print("Edge conclusion:", edge_conclusion(agg))
    return 0


def cmd_research(args) -> int:
    cfg = _cfg(args)
    from gold_trading_system.data.ingestion import load_candles
    from gold_trading_system.research.market_analysis import add_indicators
    from gold_trading_system.research.regime_detection import classify_regimes, current_regime
    from gold_trading_system.research.statistical_analysis import statistical_summary, add_sessions
    df = add_sessions(add_indicators(load_candles(args.input), cfg))
    regimes = classify_regimes(df)
    _print_json({
        "rows": len(df),
        "current_regime": current_regime(df),
        "regime_counts": regimes.value_counts().to_dict(),
        "session_counts": df["session"].value_counts().to_dict() if "session" in df else {},
        "statistics": statistical_summary(df),
    })
    return 0


def cmd_demo(args) -> int:
    cfg = _cfg(args)
    from gold_trading_system.risk.risk_manager import RiskManager
    from gold_trading_system.execution.demo_runner import DemoRunner
    from gold_trading_system.research.news_filter import NewsFilter
    news = NewsFilter.from_csv(args.calendar) if args.calendar else NewsFilter()
    print(f"News filter: {news.status()}")
    risk = RiskManager(cfg)
    status_path = Path(cfg.state_dir) / "status.json"
    state_path = Path(cfg.state_dir) / "runner_state.json"

    if args.mt5_demo:
        from gold_trading_system.execution.mt5_connector import MT5Connector, MT5Error
        connector = MT5Connector(cfg)
        try:
            connector.initialize()
            account = connector.account_info()
            if not account.is_demo:
                print(f"REFUSED: account on {account.server!r} is not demo. No orders possible.")
                return 3
            mode = "MT5 DEMO (orders enabled)" if args.execute_demo else "MT5 demo dry-run (no orders)"
            print(f"Connected: {account.server} balance={account.balance} {account.currency} — {mode}")
            runner = DemoRunner(cfg, connector, risk_manager=risk, news_filter=news,
                                status_path=status_path, state_path=state_path)
            summary = runner.run_live_poll(poll_seconds=args.poll_seconds,
                                           max_iterations=args.max_iterations,
                                           execute_demo=args.execute_demo)
            _print_json(summary)
            return 0
        except MT5Error as exc:
            print(f"MT5 error: {exc}")
            return 3
        finally:
            try:
                connector.shutdown()
            except Exception:
                pass

    if args.execute_demo:
        print("REFUSED: --execute-demo requires --mt5-demo (paper mode never places orders).")
        return 3
    if not args.input:
        print("Paper dry-run needs candle data: --input file.csv "
              "(or generate examples/synthetic_sample_m1.csv for a smoke test).")
        return 2
    from gold_trading_system.data.ingestion import load_candles
    from gold_trading_system.execution.paper_broker import PaperBroker
    df = load_candles(args.input)
    broker = PaperBroker(cfg, balance=args.balance)
    runner = DemoRunner(cfg, broker, risk_manager=risk, news_filter=news,
                        status_path=status_path, state_path=state_path)
    summary = runner.run_replay(df, max_iterations=args.max_iterations)
    _print_json(summary)
    print("Paper dry-run only: no real or demo order was placed.")
    return 0


def cmd_dashboard(args) -> int:
    cfg = _cfg(args)
    from gold_trading_system.monitoring.dashboard import generate_dashboard, load_status, serve_dashboard
    status = load_status(args.status or (Path(cfg.state_dir) / "status.json"))
    summary = None
    if args.summary and Path(args.summary).exists():
        summary = json.loads(Path(args.summary).read_text(encoding="utf-8"))
        summary = summary.get("metrics") or summary.get("summary") or summary
    out = generate_dashboard(status, summary, args.out)
    print(f"Dashboard written: {out}")
    if args.serve:
        print(f"Serving {Path(args.out).parent} at http://127.0.0.1:{args.port}/ (Ctrl+C to stop)")
        serve_dashboard(Path(args.out).parent, port=args.port)
    return 0


def cmd_status(args) -> int:
    cfg = _cfg(args)
    from gold_trading_system.monitoring.dashboard import load_status
    from gold_trading_system.risk.risk_manager import RiskManager
    status = load_status(Path(cfg.state_dir) / "status.json")
    _print_json({"runner_status": status or "unavailable: no status.json yet",
                 "risk": RiskManager(cfg).status()})
    return 0


def cmd_reset_emergency(args) -> int:
    cfg = _cfg(args)
    from gold_trading_system.risk.risk_manager import RiskManager
    risk = RiskManager(cfg)
    risk.reset_emergency()
    print("Emergency stop latch explicitly reset by operator command.")
    _print_json(risk.status())
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="main.py", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None, help="path to config.json (default: ./config.json if present)")
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("audit", help="print audit/compliance doc locations and acceptance status")

    v = sub.add_parser("validate-data", help="validate a candle/tick CSV or Parquet file")
    v.add_argument("--input", required=True)
    v.add_argument("--kind", choices=["candles", "ticks"], default="candles")

    d = sub.add_parser("download-history", help="download history from MT5 DEMO terminal")
    d.add_argument("--symbol", default=None)
    d.add_argument("--timeframe", default="M1")
    d.add_argument("--count", type=int, default=50000)
    d.add_argument("--ticks", action="store_true", help="download ticks instead of candles")
    d.add_argument("--days", type=int, default=7)
    d.add_argument("--out", default="data/xauusd_m1.csv")

    b = sub.add_parser("backtest", help="run candle backtest and write reports")
    b.add_argument("--input", required=True)
    b.add_argument("--strategy", choices=["smc", "breakout", "combined"], default="breakout")
    b.add_argument("--out", default="reports/backtest")
    b.add_argument("--balance", type=float, default=1000.0)

    o = sub.add_parser("optimize", help="grid search on train, validate, out-of-sample test")
    o.add_argument("--input", required=True)
    o.add_argument("--strategy", choices=["smc", "breakout", "combined"], default="breakout")
    o.add_argument("--balance", type=float, default=1000.0)

    w = sub.add_parser("walk-forward", help="walk-forward out-of-sample evaluation")
    w.add_argument("--input", required=True)
    w.add_argument("--strategy", choices=["smc", "breakout", "combined"], default="breakout")
    w.add_argument("--windows", type=int, default=4)
    w.add_argument("--balance", type=float, default=1000.0)

    r = sub.add_parser("research", help="regime/session/statistical summary of candle data")
    r.add_argument("--input", required=True)

    dm = sub.add_parser("demo", help="paper dry-run replay (default) or MT5 demo")
    dm.add_argument("--input", default=None, help="M1 candle CSV/Parquet for paper replay")
    dm.add_argument("--max-iterations", type=int, default=None)
    dm.add_argument("--balance", type=float, default=1000.0)
    dm.add_argument("--calendar", default=None, help="economic calendar CSV (optional)")
    dm.add_argument("--mt5-demo", action="store_true", help="connect to MT5 (demo account verified)")
    dm.add_argument("--execute-demo", action="store_true",
                    help="actually place DEMO orders (requires --mt5-demo)")
    dm.add_argument("--poll-seconds", type=float, default=5.0)

    db = sub.add_parser("dashboard", help="generate local HTML dashboard")
    db.add_argument("--status", default=None)
    db.add_argument("--summary", default=None, help="backtest summary.json")
    db.add_argument("--out", default="reports/dashboard.html")
    db.add_argument("--serve", action="store_true")
    db.add_argument("--port", type=int, default=8765)

    sub.add_parser("status", help="show runner status and risk state")
    sub.add_parser("reset-emergency", help="explicitly reset the emergency-stop latch")
    return p


COMMANDS = {
    "audit": cmd_audit, "validate-data": cmd_validate_data,
    "download-history": cmd_download_history, "backtest": cmd_backtest,
    "optimize": cmd_optimize, "walk-forward": cmd_walk_forward,
    "research": cmd_research, "demo": cmd_demo, "dashboard": cmd_dashboard,
    "status": cmd_status, "reset-emergency": cmd_reset_emergency,
}


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return COMMANDS[args.command](args)
    except FileNotFoundError as exc:
        print(f"File not found: {exc.filename or exc}")
        return 2
    except ValueError as exc:
        print(f"Configuration/data error: {exc}")
        return 2
    except KeyboardInterrupt:
        print("Stopped by user (Ctrl+C). State was persisted; restart resumes safely.")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
