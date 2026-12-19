"""Persisting DataFrames to disk (Parquet when available, CSV otherwise).

Parquet is preferred for speed and dtype fidelity (including UTC-aware
timestamps) but requires the optional ``pyarrow`` package.  When pyarrow is
not installed, :func:`save_frame` transparently falls back to CSV with a
``.csv`` suffix and returns the path actually written, so callers must use
the returned path rather than assuming the requested one exists.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def _parquet_available() -> bool:
    try:
        import pyarrow  # noqa: F401
    except ImportError:
        return False
    return True


def save_frame(df: pd.DataFrame, path: str | Path) -> Path:
    """Save ``df`` to ``path``; return the path actually written.

    A ``.parquet``/``.pq`` suffix requests Parquet; without pyarrow the file
    is written as CSV next to it (suffix replaced with ``.csv``) and that
    CSV path is returned.  Parent directories are created as needed.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.suffix.lower() in {".parquet", ".pq"}:
        if _parquet_available():
            df.to_parquet(target, index=False)
            return target
        target = target.with_suffix(".csv")
    df.to_csv(target, index=False)
    return target


def load_frame(path: str | Path) -> pd.DataFrame:
    """Load a frame saved by :func:`save_frame` (CSV or Parquet).

    For CSV files a ``time`` column, when present, is parsed back to UTC
    timezone-aware datetimes so the canonical schema is restored.
    """
    source = Path(path)
    if not source.is_file():
        # Tolerate the Parquet->CSV fallback: caller asked for .parquet but
        # only the .csv sibling exists.
        fallback = source.with_suffix(".csv")
        if source.suffix.lower() in {".parquet", ".pq"} and fallback.is_file():
            source = fallback
        else:
            raise FileNotFoundError(f"data file not found: {source}")
    if source.suffix.lower() in {".parquet", ".pq"}:
        try:
            return pd.read_parquet(source)
        except ImportError as exc:
            raise ImportError(
                f"reading {source} requires pyarrow; install it or use CSV storage"
            ) from exc
    frame = pd.read_csv(source, low_memory=False)
    if "time" in frame.columns:
        frame["time"] = pd.to_datetime(frame["time"], utc=True, errors="coerce")
    return frame


def append_frame(
    path: str | Path, new_df: pd.DataFrame, time_col: str = "time"
) -> pd.DataFrame:
    """Append ``new_df`` to the stored frame at ``path``, de-duplicated.

    Existing rows are loaded (when the file exists), combined with
    ``new_df``, de-duplicated on ``time_col`` keeping the newest row,
    sorted by ``time_col``, saved back, and the combined frame is returned.
    This supports incremental history downloads where the tail overlaps.
    """
    target = Path(path)
    existing_path = target
    if not existing_path.is_file() and target.suffix.lower() in {".parquet", ".pq"}:
        csv_sibling = target.with_suffix(".csv")
        if csv_sibling.is_file():
            existing_path = csv_sibling
    if existing_path.is_file():
        combined = pd.concat([load_frame(existing_path), new_df], ignore_index=True)
    else:
        combined = new_df.copy()
    if time_col in combined.columns and len(combined) > 0:
        combined[time_col] = pd.to_datetime(combined[time_col], utc=True, errors="coerce")
        combined = combined.drop_duplicates(subset=time_col, keep="last")
        combined = combined.sort_values(time_col, kind="stable").reset_index(drop=True)
    save_frame(combined, target)
    return combined


__all__ = ["append_frame", "load_frame", "save_frame"]
