"""Load and clean the Medical Cost Personal dataset.

The target (`charges`) is a *measured* quantity -- billed medical costs -- not a
value derived arithmetically from the features. That distinction matters: it is
the reason this dataset can support a regression model at all.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "insurance.csv"

TARGET = "charges"
NUMERIC = ["age", "bmi", "children"]
CATEGORICAL = ["sex", "smoker", "region"]
FEATURES = NUMERIC + CATEGORICAL

EXPECTED_COLUMNS = ["age", "sex", "bmi", "children", "smoker", "region", "charges"]


def load_raw(path: str | Path = RAW_PATH) -> pd.DataFrame:
    """Read the untouched CSV and check that it has the expected shape/columns."""
    df = pd.read_csv(path)
    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"missing expected columns: {missing}")

    # Keep the known categories as plain strings, not pandas' nullable dtypes.
    for col in CATEGORICAL:
        df[col] = df[col].astype(str)
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Drop the single exact duplicate row and reset the index.

    Everything else is already valid: no missing values, no impossible ranges.
    Cleaning is deliberately minimal -- fabricated "fixes" would be worse than
    nothing here.
    """
    out = df.drop_duplicates().reset_index(drop=True)

    # Cheap invariants. If these ever fail, the data source changed.
    if out.isna().any().any():
        raise ValueError("unexpected missing values in clean data")
    if (out[TARGET] <= 0).any():
        raise ValueError("target must be strictly positive")
    if not set(out["smoker"].unique()) <= {"yes", "no"}:
        raise ValueError("unexpected values in 'smoker'")
    return out


def load(path: str | Path = RAW_PATH) -> pd.DataFrame:
    """Convenience: load + clean (1,337 rows)."""
    return clean(load_raw(path))


if __name__ == "__main__":  # pragma: no cover - manual inspection
    frame = load()
    print(f"shape: {frame.shape}")
    print(frame.head().to_string(index=False))
    print("\ndtypes:")
    print(frame.dtypes.to_string())
    print("\nsummary:")
    print(frame[NUMERIC + [TARGET]].describe().round(2).to_string())
