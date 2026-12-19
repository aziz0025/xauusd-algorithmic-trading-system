"""Write backtest reports: trades.csv, equity.csv, summary.json, report.html.

The HTML report is fully self-contained (inline CSS and an inline SVG
equity curve, no external assets, no JavaScript) and all dynamic text
is HTML-escaped.  ``summary.json`` contains the metrics, the config
snapshot and the seed, sanitised to strict JSON (no inf/nan).
"""
from __future__ import annotations

import html
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

TRADE_COLUMNS = [
    "entry_time", "exit_time", "direction", "entry_price", "exit_price",
    "volume", "stop_loss", "take_profit", "pnl", "gross_pnl",
    "commission", "swap", "rr", "exit_reason", "session", "regime",
    "strategy", "mae", "mfe", "bars_held",
]


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    return str(value)


def _fmt(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:,.4f}" if abs(value) < 100 else f"{value:,.2f}"
    return str(value)


def _equity_svg(equity: pd.DataFrame, width: int = 960, height: int = 300) -> str:
    if equity is None or len(equity) == 0 or "equity" not in equity.columns:
        return "<p>No equity data.</p>"
    values = [float(v) for v in equity["equity"].tolist() if math.isfinite(float(v))]
    if not values:
        return "<p>No equity data.</p>"
    # Downsample to at most ~1000 points, always keeping the last point.
    if len(values) > 1000:
        step = math.ceil(len(values) / 1000)
        sampled = values[::step]
        if sampled[-1] != values[-1]:
            sampled.append(values[-1])
        values = sampled
    low, high = min(values), max(values)
    span = (high - low) or 1.0
    pad = 8
    points = []
    for idx, value in enumerate(values):
        x = pad + idx * (width - 2 * pad) / max(len(values) - 1, 1)
        y = height - pad - (value - low) / span * (height - 2 * pad)
        points.append(f"{x:.1f},{y:.1f}")
    return (
        f'<svg viewBox="0 0 {width} {height}" width="100%" role="img" '
        f'aria-label="Equity curve from {low:.2f} to {high:.2f}">'
        f'<polyline fill="none" stroke="#2563eb" stroke-width="2" '
        f'points="{" ".join(points)}"/></svg>'
        f"<p>Equity range: {_fmt(low)} to {_fmt(high)}</p>"
    )


def _metrics_table(summary: dict) -> str:
    rows = []
    for key in sorted(summary):
        value = summary[key]
        if isinstance(value, dict):
            continue  # by_session / by_regime rendered separately below
        rows.append(
            f"<tr><td>{html.escape(str(key))}</td>"
            f"<td>{html.escape(_fmt(value))}</td></tr>"
        )
    return "<table><tr><th>Metric</th><th>Value</th></tr>" + "".join(rows) + "</table>"


def _group_table(title: str, groups: Any) -> str:
    if not isinstance(groups, dict) or not groups:
        return ""
    rows = []
    for name in sorted(groups):
        stats = groups[name] if isinstance(groups[name], dict) else {}
        cells = "".join(
            f"<td>{html.escape(_fmt(stats.get(col)))}</td>"
            for col in ("trades", "win_rate", "net_profit", "profit_factor", "expectancy")
        )
        rows.append(f"<tr><td>{html.escape(str(name))}</td>{cells}</tr>")
    return (
        f"<h2>{html.escape(title)}</h2><table><tr><th>Name</th><th>Trades</th>"
        "<th>Win rate %</th><th>Net profit</th><th>Profit factor</th>"
        f"<th>Expectancy</th></tr>{''.join(rows)}</table>"
    )


def _trades_table(trades: list[dict]) -> str:
    if not trades:
        return "<p>No trades.</p>"
    header = "".join(f"<th>{html.escape(col)}</th>" for col in TRADE_COLUMNS)
    rows = []
    for trade in trades:
        cells = "".join(
            f"<td>{html.escape(_fmt(trade.get(col)))}</td>" for col in TRADE_COLUMNS
        )
        rows.append(f"<tr>{cells}</tr>")
    return f"<table><tr>{header}</tr>{''.join(rows)}</table>"


def write_reports(result: Any, out_dir: str | Path) -> dict[str, str]:
    """Write all report files for a ``BacktestResult``; return their paths."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    trades = list(getattr(result, "trades", []) or [])
    equity = getattr(result, "equity", None)
    summary = dict(getattr(result, "summary", {}) or {})
    snapshot = dict(getattr(result, "config_snapshot", {}) or {})

    trades_frame = pd.DataFrame(trades)
    for col in TRADE_COLUMNS:
        if col not in trades_frame.columns:
            trades_frame[col] = pd.Series(dtype=object)
    ordered = TRADE_COLUMNS + [c for c in trades_frame.columns if c not in TRADE_COLUMNS]
    trades_path = out / "trades.csv"
    trades_frame[ordered].to_csv(trades_path, index=False)

    equity_path = out / "equity.csv"
    if isinstance(equity, pd.DataFrame):
        equity.to_csv(equity_path, index=False)
    else:
        pd.DataFrame(columns=["time", "balance", "equity"]).to_csv(equity_path, index=False)

    summary_path = out / "summary.json"
    payload = _json_safe(
        {
            "summary": summary,
            "config_snapshot": snapshot,
            "seed": snapshot.get("seed"),
        }
    )
    summary_path.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")

    html_path = out / "report.html"
    document = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Backtest report</title>
<style>
body {{ font-family: system-ui, sans-serif; margin: 2rem; color: #111; }}
table {{ border-collapse: collapse; margin: 1rem 0; font-size: 0.85rem; }}
th, td {{ border: 1px solid #ccc; padding: 0.3rem 0.6rem; text-align: right; }}
th {{ background: #f3f4f6; }} td:first-child, th:first-child {{ text-align: left; }}
</style></head><body>
<h1>Backtest report</h1>
<p>Past backtest performance does not guarantee future results. Costs
(spread, slippage, commission, swap) are modelled as documented in the
engine; verify on a demo account before any live use.</p>
<h2>Equity curve</h2>
{_equity_svg(equity if isinstance(equity, pd.DataFrame) else pd.DataFrame())}
<h2>Metrics</h2>
{_metrics_table(summary)}
{_group_table("By session", summary.get("by_session"))}
{_group_table("By regime", summary.get("by_regime"))}
<h2>Trades</h2>
{_trades_table(trades)}
<h2>Config snapshot</h2>
<pre>{html.escape(json.dumps(_json_safe(snapshot), indent=2))}</pre>
</body></html>
"""
    html_path.write_text(document, encoding="utf-8")

    return {
        "trades_csv": str(trades_path), "trades": str(trades_path),
        "equity_csv": str(equity_path), "equity": str(equity_path),
        "summary_json": str(summary_path), "summary": str(summary_path),
        "report_html": str(html_path), "html": str(html_path),
    }
