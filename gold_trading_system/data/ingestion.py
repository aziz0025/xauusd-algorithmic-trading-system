"""Loading candle and tick data from CSV / Parquet files.

Canonical schemas produced by this module:

* Candles: ``time`` (UTC, timezone-aware), ``open``, ``high``, ``low``,
  ``close``, ``tick_volume``, ``spread`` (``NaN`` when the source has no
  spread column; preserved in source units — MetaTrader exports spread in
  *points*, plain CSVs usually in price units, so check magnitude before
  comparing against limits).  A ``real_volume`` column is preserved when
  the source provides one.
* Ticks: ``time`` (UTC, timezone-aware), ``bid``, ``ask``, ``last``,
  ``volume``.

Important: **tick volume is not real volume.**  In MetaTrader, tick volume
is merely the number of price updates (ticks) inside a bar; it is a broker-
and feed-specific activity proxy, not the number of contracts/lots traded.
Real (exchange) volume for spot XAUUSD generally does not exist.  Never
treat ``tick_volume`` as traded volume; it is only usable as a relative
activity measure within one feed.

Accepted CSV layouts include plain headers (``time,open,high,low,close,
tick_volume``), MetaTrader 5 exports (``<DATE> <TIME> <OPEN> <HIGH> <LOW>
<CLOSE> <TICKVOL> <VOL> <SPREAD>``, often tab-separated), single-letter
OHLC headers, and epoch-seconds (or milliseconds) timestamps.  Delimiters
(comma / tab / semicolon) are detected from the header line.

Rows are sorted by ``time`` (stable) but duplicates are *kept*, so that
:mod:`.validation` can report them; use
:func:`.historical_data.merge_candles` to de-duplicate.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd

#: MT5-style timeframe name -> pandas frequency string usable with
#: ``DataFrame.resample``.  Minute-based frequencies are used for intraday
#: bars so the strings work across pandas versions.
TIMEFRAMES: dict[str, str] = {
    "M1": "1min",
    "M2": "2min",
    "M3": "3min",
    "M5": "5min",
    "M10": "10min",
    "M15": "15min",
    "M30": "30min",
    "H1": "60min",
    "H4": "240min",
    "D1": "1D",
    "W1": "1W",
    "MN1": "1ME",
}

#: Length of each timeframe in minutes (``None`` for calendar bars).
TIMEFRAME_MINUTES: dict[str, int | None] = {
    "M1": 1, "M2": 2, "M3": 3, "M5": 5, "M10": 10, "M15": 15, "M30": 30,
    "H1": 60, "H4": 240, "D1": 1440, "W1": 10080, "MN1": None,
}

_CANDLE_ALIASES: dict[str, str] = {
    "open": "open", "o": "open",
    "high": "high", "h": "high",
    "low": "low", "l": "low",
    "close": "close", "c": "close",
    "tickvol": "tick_volume", "tick_vol": "tick_volume",
    "tick_volume": "tick_volume", "tickvolume": "tick_volume",
    "volume": "tick_volume", "vol": "real_volume",
    "real_volume": "real_volume", "realvol": "real_volume",
    "spread": "spread",
}

_TICK_ALIASES: dict[str, str] = {
    "bid": "bid", "ask": "ask",
    "last": "last", "price": "last",
    "volume": "volume", "vol": "volume", "qty": "volume",
}

_TIME_ALIASES = {"time", "datetime", "timestamp", "date_time", "ts"}


def _normalise_column(name: object) -> str:
    """Normalise a raw header: ``<TICKVOL>`` -> ``tickvol``, spaces -> ``_``."""
    text = str(name).strip().strip("<>").strip().lower()
    return text.replace(" ", "_").replace("-", "_")


def _detect_separator(path: Path) -> str:
    """Detect the CSV delimiter from the first non-empty line."""
    with path.open("r", encoding="utf-8-sig", errors="replace") as handle:
        for line in handle:
            if line.strip():
                counts = {sep: line.count(sep) for sep in ("\t", ";", ",")}
                best = max(counts, key=lambda s: counts[s])
                return best if counts[best] > 0 else ","
    return ","


def _parse_time_column(df: pd.DataFrame) -> pd.Series:
    """Build a UTC tz-aware time series from date/time columns of ``df``.

    Handles a combined datetime column, separate ``date`` + ``time``
    columns (MT5 export style, dates like ``2024.01.02``), and numeric epoch
    seconds/milliseconds.  Naive timestamps are assumed to already be UTC;
    use :func:`.historical_data.ensure_utc` to convert from a known source
    timezone instead.
    """
    columns = list(df.columns)
    if "date" in columns and "time" in columns:
        combined = (
            df["date"].astype(str).str.strip()
            + " "
            + df["time"].astype(str).str.strip()
        )
        return pd.to_datetime(combined, utc=True, format="mixed", errors="coerce")
    for candidate in ("time", "datetime", "timestamp", "date_time", "ts", "date"):
        if candidate in columns:
            raw = df[candidate]
            numeric = pd.to_numeric(raw, errors="coerce")
            if numeric.notna().mean() > 0.9 and len(raw) > 0:
                median = float(numeric.median())
                if median > 1e11:  # epoch milliseconds
                    return pd.to_datetime(numeric, unit="ms", utc=True, errors="coerce")
                if median > 1e8:  # epoch seconds
                    return pd.to_datetime(numeric, unit="s", utc=True, errors="coerce")
            return pd.to_datetime(raw, utc=True, format="mixed", errors="coerce")
    raise ValueError(
        f"no time column found (looked for date/time/datetime/timestamp); "
        f"columns present: {columns}"
    )


def _normalise_frame(
    raw: pd.DataFrame, aliases: dict[str, str], required: list[str], kind: str
) -> pd.DataFrame:
    """Rename columns via ``aliases``, parse time, coerce numerics, sort."""
    df = raw.copy()
    df.columns = [_normalise_column(c) for c in df.columns]
    # Drop fully-empty trailing columns some exporters add.
    df = df.loc[:, [c for c in df.columns if c and not c.startswith("unnamed")]]
    times = _parse_time_column(df)
    rename = {c: aliases[c] for c in df.columns if c in aliases}
    df = df.rename(columns=rename)
    # If both <VOL> (real) and a plain volume mapped to tick_volume exist,
    # keep the first occurrence of each canonical name.
    df = df.loc[:, ~df.columns.duplicated(keep="first")]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            f"{kind} data is missing required column(s) {missing}; "
            f"columns present: {list(raw.columns)}"
        )
    out = pd.DataFrame({"time": times})
    for column in df.columns:
        if column in {"date", "time", "datetime", "timestamp", "date_time", "ts"}:
            continue
        out[column] = pd.to_numeric(df[column], errors="coerce").to_numpy()
    out = out.dropna(subset=["time"])
    out = out.sort_values("time", kind="stable").reset_index(drop=True)
    return out


def _normalise_candles(raw: pd.DataFrame) -> pd.DataFrame:
    out = _normalise_frame(
        raw, _CANDLE_ALIASES, ["open", "high", "low", "close"], "candle"
    )
    if "tick_volume" not in out.columns:
        out["tick_volume"] = np.nan
    if "spread" not in out.columns:
        out["spread"] = np.nan
    ordered = ["time", "open", "high", "low", "close", "tick_volume", "spread"]
    if "real_volume" in out.columns:
        ordered.append("real_volume")
    extras = [c for c in out.columns if c not in ordered]
    return out[ordered + extras]


def _normalise_ticks(raw: pd.DataFrame) -> pd.DataFrame:
    out = _normalise_frame(raw, _TICK_ALIASES, ["bid", "ask"], "tick")
    for column in ("last", "volume"):
        if column not in out.columns:
            out[column] = 0.0
    ordered = ["time", "bid", "ask", "last", "volume"]
    extras = [c for c in out.columns if c not in ordered]
    return out[ordered + extras]


def _is_parquet(path: Path) -> bool:
    return path.suffix.lower() in {".parquet", ".pq"}


def _read_parquet(path: Path) -> pd.DataFrame:
    try:
        return pd.read_parquet(path)
    except ImportError as exc:
        raise ImportError(
            f"reading {path} requires pyarrow (or fastparquet); "
            "install pyarrow or convert the file to CSV"
        ) from exc


def _iter_raw_chunks(path: Path, chunksize: int) -> Iterator[pd.DataFrame]:
    if _is_parquet(path):
        frame = _read_parquet(path)
        for start in range(0, len(frame), chunksize):
            yield frame.iloc[start:start + chunksize]
        return
    separator = _detect_separator(path)
    with pd.read_csv(
        path, sep=separator, chunksize=chunksize, encoding="utf-8-sig",
        low_memory=False,
    ) as reader:
        yield from reader


def _load(path: str | Path, chunksize: int | None, kind: str) -> pd.DataFrame:
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"{kind} data file not found: {file_path}")
    normalise = _normalise_candles if kind == "candle" else _normalise_ticks
    if chunksize is not None:
        parts = [normalise(chunk) for chunk in _iter_raw_chunks(file_path, chunksize)]
        if not parts:
            return normalise(pd.DataFrame(columns=["time", "open", "high", "low", "close"])
                             if kind == "candle" else
                             pd.DataFrame(columns=["time", "bid", "ask"]))
        combined = pd.concat(parts, ignore_index=True)
        return combined.sort_values("time", kind="stable").reset_index(drop=True)
    if _is_parquet(file_path):
        return normalise(_read_parquet(file_path))
    separator = _detect_separator(file_path)
    raw = pd.read_csv(file_path, sep=separator, encoding="utf-8-sig", low_memory=False)
    return normalise(raw)


def load_candles(path: str | Path, chunksize: int | None = None) -> pd.DataFrame:
    """Load candles from a CSV or Parquet file into the canonical schema.

    ``time`` is UTC tz-aware; ``tick_volume`` is the count of price updates
    per bar (not real traded volume — see module docstring); ``spread`` is in
    price units and ``NaN`` when the source does not provide it.  With
    ``chunksize`` the file is read in pieces and concatenated, which bounds
    peak memory for the raw parse.
    """
    return _load(path, chunksize, "candle")


def iter_candle_chunks(path: str | Path, chunksize: int = 100_000) -> Iterator[pd.DataFrame]:
    """Yield normalised candle chunks from a CSV/Parquet file, in file order."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"candle data file not found: {file_path}")
    for chunk in _iter_raw_chunks(file_path, chunksize):
        yield _normalise_candles(chunk)


def load_ticks(path: str | Path, chunksize: int | None = None) -> pd.DataFrame:
    """Load ticks from a CSV or Parquet file.

    Columns: ``time`` (UTC tz-aware), ``bid``, ``ask``, ``last``, ``volume``
    (``last``/``volume`` default to 0.0 when absent, as on most spot feeds).
    """
    return _load(path, chunksize, "tick")


def iter_tick_chunks(path: str | Path, chunksize: int = 100_000) -> Iterator[pd.DataFrame]:
    """Yield normalised tick chunks from a CSV/Parquet file, in file order."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"tick data file not found: {file_path}")
    for chunk in _iter_raw_chunks(file_path, chunksize):
        yield _normalise_ticks(chunk)


__all__ = [
    "TIMEFRAMES",
    "TIMEFRAME_MINUTES",
    "iter_candle_chunks",
    "iter_tick_chunks",
    "load_candles",
    "load_ticks",
]
