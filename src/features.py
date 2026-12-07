"""Feature engineering.

The whole project turns on one transformation:

    bmi_smoker = bmi * 1[smoker == yes]

It lets the model fit a *different slope* of cost on BMI for smokers and
non-smokers instead of one compromise slope. `age_smoker` exists only so the
report can show that adding it changes nothing.

These are row-wise arithmetic operations, so they cannot leak information across
train/test folds and are safe to compute before splitting.
"""

from __future__ import annotations

import pandas as pd

from .data import CATEGORICAL, NUMERIC, TARGET

INTERACTION_COLUMNS = ["bmi_smoker", "age_smoker"]

#: Interactions expressed as (new_column, (base_column, indicator_column)).
INTERACTIONS: dict[str, tuple[str, str]] = {
    "bmi_smoker": ("bmi", "smoker"),
    "age_smoker": ("age", "smoker"),
}


def add_interactions(
    df: pd.DataFrame,
    interactions: tuple[str, ...] = ("bmi_smoker", "age_smoker"),
) -> pd.DataFrame:
    """Return a copy of `df` with the smoker interactions as float columns.

    Idempotent: calling it twice does not duplicate columns. It only needs
    `bmi`, `age` and `smoker`, so it also works on a single-row inference frame.
    """
    out = df.copy()
    is_smoker = (out["smoker"].astype(str).str.lower() == "yes").astype(float)

    for name in interactions:
        if name not in INTERACTIONS:
            raise KeyError(f"unknown interaction {name!r}; known: {list(INTERACTIONS)}")
        base_col, _ = INTERACTIONS[name]
        out[name] = out[base_col].astype(float) * is_smoker
    return out


def model_frame(df: pd.DataFrame, with_interactions: bool = True) -> pd.DataFrame:
    """Feature columns only (no target), optionally with interactions."""
    frame = add_interactions(df) if with_interactions else df.copy()
    cols = NUMERIC + CATEGORICAL
    if with_interactions:
        cols = cols + INTERACTION_COLUMNS
    return frame[cols]


def check_columns(df: pd.DataFrame) -> None:
    """Fail loudly if the frame is not what downstream code expects."""
    expected = set(NUMERIC + CATEGORICAL)
    missing = expected - set(df.columns)
    if missing:
        raise ValueError(f"missing feature columns: {sorted(missing)}")
    if TARGET in df.columns and df[TARGET].isna().any():
        raise ValueError("nulls in target")
