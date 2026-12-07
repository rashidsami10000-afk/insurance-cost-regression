"""Score one person with the saved pipeline.

The saved object is the *whole* pipeline -- interactions, scaling, encoding and
model -- so there is no way to feed it features that differ from training.

    python -m src.predict --age 35 --bmi 31 --children 2 --smoker yes
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd

from .data import CATEGORICAL, NUMERIC, ROOT

DEFAULT_MODEL = ROOT / "models" / "ols_interaction.joblib"


def load_model(path: str | Path = DEFAULT_MODEL):
    """Load the persisted pipeline from disk."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found -- run `python -m src.train` first."
        )
    return joblib.load(path)


def predict_cost(
    model,
    *,
    age: float,
    bmi: float,
    children: int,
    sex: str = "female",
    smoker: str = "no",
    region: str = "southeast",
) -> float:
    """Predict annual charges in dollars for a single person."""
    smoker = smoker.lower()
    if smoker not in {"yes", "no"}:
        raise ValueError("smoker must be 'yes' or 'no'")
    if not 0 <= children <= 10:
        raise ValueError("children should be a small non-negative count")
    if not 10 <= bmi <= 70:
        raise ValueError("bmi outside the plausible range 10-70")

    row = pd.DataFrame(
        [
            {
                "age": age,
                "bmi": bmi,
                "children": children,
                "sex": sex.lower(),
                "smoker": smoker,
                "region": region.lower(),
            }
        ]
    )[NUMERIC + CATEGORICAL]

    return float(model.predict(row)[0])


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict annual medical charges.")
    parser.add_argument("--age", type=float, default=35)
    parser.add_argument("--bmi", type=float, default=31.0)
    parser.add_argument("--children", type=int, default=2)
    parser.add_argument("--sex", default="female")
    parser.add_argument("--smoker", default="yes", choices=["yes", "no"])
    parser.add_argument("--region", default="southeast")
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    args = parser.parse_args()

    model = load_model(args.model)
    cost = predict_cost(
        model,
        age=args.age,
        bmi=args.bmi,
        children=args.children,
        sex=args.sex,
        smoker=args.smoker,
        region=args.region,
    )
    print(f"predicted annual charges: ${cost:,.0f}")


if __name__ == "__main__":
    main()
