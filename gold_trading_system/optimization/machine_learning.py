"""Optional machine-learning helpers (guarded imports).

scikit-learn and optuna are *optional* dependencies: when they are not
installed these functions return ``{"available": False, "reason": ...}``
instead of raising.

Leakage guard: this module splits chronologically (never shuffled),
but it cannot know how features/labels were built.  The **caller** must
guarantee that every feature row uses only data available at that row's
timestamp, and that labels (which look ``label_horizon`` bars into the
future) do not overlap the next split.  Pass ``label_horizon_bars`` to
purge that many rows at each split boundary.  If the feature frame has
a ``time``/``timestamp`` column it is dropped from the features and
checked to be monotonically increasing.
"""
from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import pandas as pd


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return _json_safe(float(value))
    return str(value)


def train_classifier(
    features_df: pd.DataFrame,
    labels: Any,
    seed: int = 42,
    label_horizon_bars: int = 0,
) -> dict:
    """Train a RandomForest classifier with a chronological 70/15/15 split.

    Returns a JSON-serialisable metadata dict with test-set
    accuracy/precision/recall (weighted averages), validation accuracy,
    feature importances and split sizes -- or an ``available: False``
    dict when scikit-learn is missing or there is too little data.
    The trained model object itself is *not* returned (metadata only);
    persist metadata with :func:`save_model_metadata`.
    """
    frame = features_df.copy().reset_index(drop=True)
    for time_col in ("time", "timestamp"):
        if time_col in frame.columns:
            stamps = pd.to_datetime(frame[time_col], utc=True, errors="coerce")
            if not stamps.is_monotonic_increasing:
                raise ValueError(
                    f"{time_col} column is not monotonically increasing; "
                    "refusing to train on shuffled time series data"
                )
            frame = frame.drop(columns=[time_col])
    numeric = frame.select_dtypes(include=[np.number])
    y = pd.Series(list(labels)).reset_index(drop=True)
    if len(numeric) != len(y):
        raise ValueError("features_df and labels have different lengths")
    usable = numeric.notna().all(axis=1) & y.notna()
    numeric = numeric[usable].reset_index(drop=True)
    y = y[usable].reset_index(drop=True)
    feature_names = list(numeric.columns)

    n = len(numeric)
    purge = max(int(label_horizon_bars), 0)
    train_end = int(n * 0.70)
    val_end = train_end + int(n * 0.15)
    splits = {
        "train": (0, max(train_end - purge, 0)),
        "validation": (train_end, max(val_end - purge, train_end)),
        "test": (val_end, n),
    }
    split_sizes = {name: max(end - start, 0) for name, (start, end) in splits.items()}
    base_meta = {
        "feature_names": feature_names,
        "n_samples": int(n),
        "split_sizes": split_sizes,
        "seed": int(seed),
        "label_horizon_bars": purge,
        "split": "chronological 70/15/15",
    }
    if n < 30 or split_sizes["train"] < 10 or split_sizes["test"] < 5:
        return {"available": False, "reason": "not enough usable samples", **base_meta}
    if y.iloc[splits["train"][0]:splits["train"][1]].nunique() < 2:
        return {"available": False, "reason": "training labels have a single class",
                **base_meta}

    try:
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.metrics import accuracy_score, precision_score, recall_score
    except ImportError as exc:
        return {"available": False, "reason": f"scikit-learn not installed: {exc}",
                **base_meta}

    def xy(name: str):
        start, end = splits[name]
        return numeric.iloc[start:end], y.iloc[start:end]

    x_train, y_train = xy("train")
    x_val, y_val = xy("validation")
    x_test, y_test = xy("test")
    model = RandomForestClassifier(
        n_estimators=300,
        random_state=int(seed),
        n_jobs=-1,
        class_weight="balanced_subsample",
    )
    model.fit(x_train, y_train)
    test_pred = model.predict(x_test)
    importances = {
        name: float(value)
        for name, value in sorted(
            zip(feature_names, model.feature_importances_),
            key=lambda pair: pair[1],
            reverse=True,
        )
    }
    meta = {
        "available": True,
        "model": "RandomForestClassifier(n_estimators=300)",
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "classes": [str(c) for c in model.classes_],
        "metrics": {
            "test_accuracy": float(accuracy_score(y_test, test_pred)),
            "test_precision_weighted": float(
                precision_score(y_test, test_pred, average="weighted", zero_division=0)
            ),
            "test_recall_weighted": float(
                recall_score(y_test, test_pred, average="weighted", zero_division=0)
            ),
            "validation_accuracy": (
                float(accuracy_score(y_val, model.predict(x_val))) if len(x_val) else None
            ),
        },
        "feature_importances": importances,
        **base_meta,
    }
    return _json_safe(meta)


def save_model_metadata(meta: dict, path: str | Path) -> str:
    """Write model metadata as JSON (creating parent dirs); return the path."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(_json_safe(meta), indent=2, allow_nan=False), encoding="utf-8"
    )
    return str(target)


def optuna_search(
    objective: Callable[[dict], float],
    param_space: dict[str, Any],
    n_trials: int = 20,
    seed: int = 42,
) -> dict:
    """Optional Optuna search (maximisation) with guarded import.

    ``param_space`` entries follow the random-search convention:
    ``(low, high)`` float, ``(low, high, "int")``, or a list of choices.
    ``objective(params)`` returns a float score to maximise (use
    ``robust_score``).  Returns an ``available: False`` dict when
    optuna is not installed.
    """
    try:
        import optuna
    except ImportError as exc:
        return {"available": False, "reason": f"optuna not installed: {exc}"}

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def _objective(trial: Any) -> float:
        params: dict[str, Any] = {}
        for name, spec in param_space.items():
            if isinstance(spec, list):
                params[name] = trial.suggest_categorical(name, spec)
            elif isinstance(spec, tuple) and len(spec) == 3 and spec[2] == "int":
                params[name] = trial.suggest_int(name, int(spec[0]), int(spec[1]))
            elif isinstance(spec, tuple) and len(spec) == 2:
                params[name] = trial.suggest_float(name, float(spec[0]), float(spec[1]))
            else:
                params[name] = spec
        return float(objective(params))

    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=int(seed))
    )
    study.optimize(_objective, n_trials=max(int(n_trials), 1))
    return _json_safe(
        {
            "available": True,
            "best_params": dict(study.best_params),
            "best_value": float(study.best_value),
            "n_trials": len(study.trials),
            "seed": int(seed),
        }
    )
