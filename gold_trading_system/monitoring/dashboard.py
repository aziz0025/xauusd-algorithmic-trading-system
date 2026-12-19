"""Self-contained HTML status dashboard (inline CSS, no external assets).

Honesty rules: values are shown exactly as supplied in ``status`` /
``summary``; anything missing renders as ``unavailable`` (never invented),
and a heartbeat older than ``stale_after_seconds`` gets a prominent STALE
banner with the original timestamp.
"""
from __future__ import annotations

import html
import json
from datetime import datetime, timezone
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

_CSS = """
:root{color-scheme:dark}
body{font-family:system-ui,-apple-system,'Segoe UI',sans-serif;background:#0b1220;
 color:#e6edf7;margin:0;padding:24px}
h1{font-size:22px;margin:0 0 4px}
.sub{color:#8fa3bf;margin:0 0 20px;font-size:13px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:16px}
section{background:#111c30;border:1px solid #22365a;border-radius:10px;padding:16px}
h2{font-size:15px;margin:0 0 12px;color:#7cc4ff;text-transform:uppercase;letter-spacing:.06em}
table{width:100%;border-collapse:collapse;font-size:14px}
td{padding:5px 0;border-bottom:1px solid #1c2c47;vertical-align:top}
td.k{color:#8fa3bf;width:45%}
td.v{text-align:right;font-variant-numeric:tabular-nums;word-break:break-word}
.stale{background:#5a1616;border:1px solid #a33;color:#ffd7d7;border-radius:10px;
 padding:14px 16px;margin:0 0 16px;font-weight:600}
.unavailable{color:#8fa3bf;font-style:italic}
footer{color:#5f7492;font-size:12px;margin-top:20px}
""".strip()


def load_status(path: str | Path | None) -> dict | None:
    """Read a status JSON file; ``None`` if missing/invalid/not an object."""
    if path is None:
        return None
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _parse_timestamp(value: Any) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    if isinstance(value, (int, float)):
        try:
            return datetime.fromtimestamp(float(value), tz=timezone.utc)
        except (OSError, ValueError):
            return None
    text = str(value).strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _fmt(value: Any) -> str:
    if value is None or value == "":
        return '<span class="unavailable">unavailable</span>'
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return html.escape(f"{value:,.2f}")
    if isinstance(value, (dict, list)):
        scalars = {k: v for k, v in value.items()
                   if not isinstance(v, (dict, list))} if isinstance(value, dict) else {}
        if scalars:
            return html.escape(", ".join(f"{k}={v}" for k, v in scalars.items()))
        return html.escape(json.dumps(value, default=str))
    return html.escape(str(value))


def _section(title: str, rows: list[tuple[str, Any]]) -> str:
    body = "".join(
        f'<tr><td class="k">{html.escape(label)}</td><td class="v">{_fmt(value)}</td></tr>'
        for label, value in rows)
    return f"<section><h2>{html.escape(title)}</h2><table>{body}</table></section>"


def _nested(data: dict | None, *keys: str) -> dict:
    current: Any = data or {}
    for key in keys:
        if not isinstance(current, dict):
            return {}
        current = current.get(key) or {}
    return current if isinstance(current, dict) else {}


def _first(*values: Any) -> Any:
    for value in values:
        if value is not None and value != "":
            return value
    return None


def generate_dashboard(status: dict | None, summary: dict | None,
                       out_path: str | Path,
                       stale_after_seconds: float = 120) -> Path:
    """Render the dashboard HTML to ``out_path`` and return the path."""
    status = status if isinstance(status, dict) else {}
    summary = summary if isinstance(summary, dict) else {}
    account = _nested(status, "account")
    market = _nested(status, "market")
    risk = status.get("risk") if isinstance(status.get("risk"), dict) else {}

    raw_timestamp = _first(status.get("timestamp"), status.get("updated_at"),
                           status.get("heartbeat"))
    heartbeat = _parse_timestamp(raw_timestamp)
    now = datetime.now(timezone.utc)
    age = (now - heartbeat).total_seconds() if heartbeat else None
    stale = bool(status.get("stale")) or (age is not None and age > stale_after_seconds)

    banner = ""
    if stale:
        banner = (f'<div class="stale">STALE — runner heartbeat is old '
                  f'(timestamp: {html.escape(str(raw_timestamp))}'
                  + (f", {age:.0f}s ago" if age is not None else "")
                  + "). Values below may no longer be current.</div>")
    elif not status:
        banner = ('<div class="stale">No runner status available yet — '
                  "start the demo/paper runner to produce status.json.</div>")

    account_rows = [
        ("Mode", _first(status.get("mode"), summary.get("mode"))),
        ("Account", _first(account.get("login"), account.get("account"),
                           status.get("account") if not account else None)),
        ("Server", _first(account.get("server"), status.get("server"))),
        ("Demo account", _first(account.get("is_demo"), account.get("demo"),
                                status.get("is_demo"), status.get("demo"))),
        ("Currency", account.get("currency")),
        ("Balance", _first(account.get("balance"), summary.get("balance"))),
        ("Equity", _first(account.get("equity"), summary.get("equity"))),
        ("Open positions", _first(status.get("open_positions"),
                                  len(status["open_tickets"])
                                  if isinstance(status.get("open_tickets"), list) else None)),
    ]
    performance_rows = [
        ("Iterations", summary.get("iterations")),
        ("Signals", summary.get("signals")),
        ("Orders placed", summary.get("orders")),
        ("Blocked", summary.get("blocked")),
        ("Closed trades", _first(summary.get("closed"), summary.get("trades"),
                                 summary.get("total_trades"))),
        ("Net P/L", _first(summary.get("net_pnl"), summary.get("pnl"),
                           summary.get("realized_pnl"))),
        ("Win rate", summary.get("win_rate")),
        ("Max drawdown", summary.get("max_drawdown")),
    ]
    market_rows = [
        ("Symbol", _first(market.get("symbol"), status.get("symbol"))),
        ("Last price", _first(market.get("last_price"), market.get("price"),
                              status.get("last_price"))),
        ("Spread (points)", _first(market.get("spread_points"),
                                   market.get("spread"), status.get("spread_points"))),
        ("Bias", _first(market.get("bias"), status.get("bias"))),
        ("Signal status", _first(market.get("signal_status"),
                                 status.get("signal_status"))),
        ("Bar time", _first(market.get("bar_time"), status.get("bar_time"))),
        ("Heartbeat", raw_timestamp),
    ]
    if risk:
        risk_rows = [(str(k).replace("_", " ").title(), v)
                     for k, v in risk.items() if not isinstance(v, (dict, list))]
        if not risk_rows:
            risk_rows = [("Risk status", risk)]
    else:
        risk_rows = [("Risk status", _first(status.get("risk_status"),
                                            summary.get("risk_status")))]

    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>XAUUSD Trading System — Status</title><style>{_CSS}</style></head>
<body>
<h1>XAUUSD Algorithmic Trading System</h1>
<p class="sub">Demo / paper only — live trading is hard-disabled.
Generated {html.escape(now.isoformat())}.</p>
{banner}
<div class="grid">
{_section("Account", account_rows)}
{_section("Performance", performance_rows)}
{_section("Market", market_rows)}
{_section("Risk", risk_rows)}
</div>
<footer>Missing values are shown as unavailable; nothing on this page is estimated.</footer>
</body></html>
"""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    return out


def serve_dashboard(directory: str | Path, port: int = 8765,
                    host: str = "127.0.0.1") -> None:
    """Serve ``directory`` over local HTTP. Blocking; Ctrl+C stops it."""
    handler = partial(SimpleHTTPRequestHandler, directory=str(directory))
    with ThreadingHTTPServer((host, int(port)), handler) as server:
        print(f"Serving {directory} at http://{host}:{port}/ (Ctrl+C to stop)")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nDashboard server stopped.")


__all__ = ["generate_dashboard", "load_status", "serve_dashboard"]
