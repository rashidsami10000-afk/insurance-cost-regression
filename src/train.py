"""The experiment ladder: fit every model with the same 5 folds, then report.

Run from the project root:

    python -m src.train

Writes:
    reports/results.csv        one row per model, cross-validated
    reports/results.md         the same table as markdown (copied into README)
    reports/folds.csv          per-fold metrics, for the fold-spread columns
    reports/coefficients.csv   coefficients of the interpretable OLS
    models/ols_interaction.joblib   primary artifact (preprocessing + model)
    models/hist_gradient_boosting.joblib
    reports/figures/*.png
"""

from __future__ import annotations

from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from . import plots
from .data import CATEGORICAL, NUMERIC, ROOT, TARGET, load
from .features import INTERACTION_COLUMNS, add_interactions
from .inference import coefficient_table, format_table, summary as inference_summary

SEED = 42
N_SPLITS = 5
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

BASE_NUMERIC = tuple(NUMERIC)
BMI_INTERACTION = BASE_NUMERIC + ("bmi_smoker",)
BOTH_INTERACTIONS = BASE_NUMERIC + tuple(INTERACTION_COLUMNS)


@dataclass(frozen=True)
class Spec:
    """One rung of the ladder."""

    key: str
    label: str
    family: str
    estimator: str
    numeric: tuple[str, ...] = BASE_NUMERIC
    log_target: bool = False


def _estimator(name: str):
    if name == "linear":
        return LinearRegression()
    if name == "dummy":
        return DummyRegressor(strategy="mean")
    if name == "forest":
        return RandomForestRegressor(
            n_estimators=400, random_state=SEED, n_jobs=-1
        )
    if name == "hist_gbm":
        return HistGradientBoostingRegressor(random_state=SEED)
    raise ValueError(f"unknown estimator {name!r}")


def build_pipeline(spec: Spec, *, scale_numeric: bool = True):
    """Preprocessing + model in one object, so it can be saved and reloaded.

    Scaling lives inside the pipeline, which means it is fitted on training folds
    only -- no leakage, and no train/serve skew later.
    """
    steps: list[tuple[str, object]] = []

    if any(col in INTERACTION_COLUMNS for col in spec.numeric):
        steps.append(
            ("interactions", FunctionTransformer(add_interactions, validate=False))
        )

    steps.append(
        (
            "pre",
            ColumnTransformer(
                [
                    (
                        "num",
                        StandardScaler() if scale_numeric else "passthrough",
                        list(spec.numeric),
                    ),
                    (
                        "cat",
                        OneHotEncoder(
                            drop="first",
                            sparse_output=False,
                            handle_unknown="ignore",
                        ),
                        CATEGORICAL,
                    ),
                ],
                remainder="drop",
            ),
        )
    )
    steps.append(("model", _estimator(spec.estimator)))
    pipe = Pipeline(steps)

    if spec.log_target:
        # log1p/expm1 are handled inside the estimator, so predict() still
        # returns dollars and every metric in this file stays comparable.
        return TransformedTargetRegressor(
            regressor=pipe, func=np.log1p, inverse_func=np.expm1
        )
    return pipe


SPECS: dict[str, Spec] = {
    s.key: s
    for s in [
        Spec("baseline_mean", "Mean predictor (baseline)", "baseline", "dummy"),
        Spec("ols", "OLS, no interaction", "linear", "linear"),
        Spec(
            "ols_bmi_smoker",
            "OLS + bmi x smoker",
            "linear",
            "linear",
            numeric=BMI_INTERACTION,
        ),
        Spec(
            "ols_bmi_age_smoker",
            "OLS + bmi x smoker + age x smoker",
            "linear",
            "linear",
            numeric=BOTH_INTERACTIONS,
        ),
        Spec("log_ols", "log(charges) OLS, no interaction", "linear", "linear", log_target=True),
        Spec(
            "log_ols_bmi_smoker",
            "log(charges) OLS + bmi x smoker",
            "linear",
            "linear",
            numeric=BMI_INTERACTION,
            log_target=True,
        ),
        Spec(
            "log_ols_bmi_age_smoker",
            "log(charges) OLS + both interactions",
            "linear",
            "linear",
            numeric=BOTH_INTERACTIONS,
            log_target=True,
        ),
        Spec("random_forest", "Random forest", "tree", "forest"),
        Spec("hist_gbm", "Histogram gradient boosting", "tree", "hist_gbm"),
    ]
}


def _unwrap(pipe):
    """Return the sklearn Pipeline inside a TransformedTargetRegressor, if any."""
    if isinstance(pipe, TransformedTargetRegressor):
        return pipe.regressor
    return pipe


def cross_validate_model(
    pipe,
    X: pd.DataFrame,
    y: np.ndarray,
    spec: Spec,
    cv: KFold,
) -> pd.DataFrame:
    """Per-fold metrics in dollars on the original scale.

    R2 is computed on dollars for every model so the rows are comparable; for the
    log-target models it is *also* computed on the log scale, because that is the
    scale those models were fitted on and it tells a different story.
    """
    rows = []
    for fold, (train_idx, test_idx) in enumerate(cv.split(X, y), start=1):
        model = clone(pipe)
        model.fit(X.iloc[train_idx], y[train_idx])
        pred = model.predict(X.iloc[test_idx])
        y_test = y[test_idx]

        row = {
            "key": spec.key,
            "label": spec.label,
            "fold": fold,
            "r2": r2_score(y_test, pred),
            "mae": mean_absolute_error(y_test, pred),
            "rmse": float(np.sqrt(mean_squared_error(y_test, pred))),
            "r2_log": np.nan,
        }
        if spec.log_target:
            safe_pred = np.clip(pred, 1e-6, None)
            row["r2_log"] = r2_score(np.log1p(y_test), np.log1p(safe_pred))
        rows.append(row)
    return pd.DataFrame(rows)


def count_design_columns(pipe, X: pd.DataFrame) -> int:
    """How many columns the model actually sees (after encoding/scaling)."""
    inner = _unwrap(pipe)
    Xt = X
    if "interactions" in inner.named_steps:
        Xt = inner.named_steps["interactions"].transform(X)
    pre = clone(inner.named_steps["pre"]).fit(Xt)
    return len(pre.get_feature_names_out())


def run_ladder(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate every rung on identical folds. Returns (summary, folds)."""
    X = df[NUMERIC + CATEGORICAL]
    y = df[TARGET].to_numpy(dtype=float)
    cv = KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

    fold_frames, summaries = [], []
    for spec in SPECS.values():
        pipe = build_pipeline(spec)
        folds = cross_validate_model(pipe, X, y, spec, cv)
        fold_frames.append(folds)
        summaries.append(
            {
                "key": spec.key,
                "label": spec.label,
                "family": spec.family,
                "log_target": spec.log_target,
                "n_features": count_design_columns(pipe, X),
                "cv_r2": folds["r2"].mean(),
                "cv_r2_std": folds["r2"].std(),
                "cv_r2_min": folds["r2"].min(),
                "cv_r2_max": folds["r2"].max(),
                "cv_mae": folds["mae"].mean(),
                "cv_mae_std": folds["mae"].std(),
                "cv_rmse": folds["rmse"].mean(),
                "cv_rmse_std": folds["rmse"].std(),
                "cv_r2_log": folds["r2_log"].mean(),
            }
        )
        print(
            f"  {spec.label:<38} R2 {folds['r2'].mean():.4f} "
            f"+/- {folds['r2'].std():.3f}   MAE ${folds['mae'].mean():,.0f}"
        )

    return pd.DataFrame(summaries), pd.concat(fold_frames, ignore_index=True)


def fit_interpretable_ols(df: pd.DataFrame) -> tuple[Pipeline, pd.DataFrame]:
    """Unscaled OLS with both interactions, so coefficients keep their units.

    The production pipelines standardise numeric inputs (good for the model, bad
    for reading coefficients), so this refit exists purely for the report.
    """
    X = add_interactions(df[NUMERIC + CATEGORICAL])
    numeric = list(NUMERIC) + INTERACTION_COLUMNS
    pre = ColumnTransformer(
        [
            ("num", "passthrough", numeric),
            ("cat", OneHotEncoder(drop="first", sparse_output=False), CATEGORICAL),
        ]
    )
    pipe = Pipeline([("pre", pre), ("model", LinearRegression())])
    pipe.fit(X, df[TARGET])

    names = pre.get_feature_names_out()
    coefs = pipe.named_steps["model"].coef_
    table = pd.DataFrame({"term": names, "coefficient": coefs})
    table["term"] = table["term"].str.replace("num__", "", regex=False).str.replace(
        "cat__", "", regex=False
    )
    intercept = float(pipe.named_steps["model"].intercept_)
    table = pd.concat(
        [table, pd.DataFrame({"term": ["intercept"], "coefficient": [intercept]})],
        ignore_index=True,
    )
    return pipe, table


def fit_final_models(df: pd.DataFrame) -> dict[str, object]:
    """Fit the rungs we keep, on all data, and persist the artifacts."""
    X = df[NUMERIC + CATEGORICAL]
    y = df[TARGET].to_numpy(dtype=float)

    primary = build_pipeline(SPECS["ols_bmi_smoker"])
    primary.fit(X, y)
    joblib.dump(primary, MODEL_DIR / "ols_interaction.joblib")

    gbm = build_pipeline(SPECS["hist_gbm"])
    gbm.fit(X, y)
    joblib.dump(gbm, MODEL_DIR / "hist_gradient_boosting.joblib")

    diagnostics = {
        "ols": build_pipeline(SPECS["ols"]).fit(X, y),
        "ols_bmi_smoker": build_pipeline(SPECS["ols_bmi_smoker"]).fit(X, y),
    }
    return {"primary": primary, "gbm": gbm, **diagnostics}


# --------------------------------------------------------------------------- #
# Report writers
# --------------------------------------------------------------------------- #
def _money(value: float) -> str:
    return f"${value:,.0f}"


def to_markdown(summary: pd.DataFrame) -> str:
    lines = [
        f"| Model | Features | CV R2 | MAE | RMSE | R2 (log scale) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in summary.itertuples():
        r2 = f"{row.cv_r2:.3f} +/- {row.cv_r2_std:.3f}"
        r2_log = "--" if np.isnan(row.cv_r2_log) else f"{row.cv_r2_log:.3f}"
        lines.append(
            f"| {row.label} | {row.n_features} | {r2} | {_money(row.cv_mae)} | "
            f"{_money(row.cv_rmse)} | {r2_log} |"
        )
    return "\n".join(lines)


def write_reports(
    summary: pd.DataFrame,
    folds: pd.DataFrame,
    coefficients: pd.DataFrame,
    inference: pd.DataFrame,
    inference_stats: dict[str, float],
) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(REPORT_DIR / "results.csv", index=False, float_format="%.6f")
    folds.to_csv(REPORT_DIR / "folds.csv", index=False, float_format="%.6f")
    coefficients.to_csv(
        REPORT_DIR / "coefficients.csv", index=False, float_format="%.4f"
    )
    inference.to_csv(
        REPORT_DIR / "coefficients_inference.csv", index=False, float_format="%.4f"
    )

    baseline = summary.loc[summary["key"] == "baseline_mean"].iloc[0]
    baseline = summary.loc[summary["key"] == "baseline_mean"].iloc[0]
    text = [
        "# Cross-validated results",
        "",
        f"{N_SPLITS}-fold CV, shuffled, `random_state={SEED}`, identical folds for "
        "every row. R2 is computed on dollars for all models so the rows are "
        "comparable; MAE and RMSE are in dollars on the original scale.",
        "",
        to_markdown(summary),
        "",
        f"Fold spread (worst to best fold) for the primary model: "
        f"{summary.loc[summary['key'] == 'ols_bmi_smoker', 'cv_r2_min'].iloc[0]:.3f}"
        " to "
        f"{summary.loc[summary['key'] == 'ols_bmi_smoker', 'cv_r2_max'].iloc[0]:.3f}.",
        "",
        "## Coefficients of the unscaled OLS, with HC3 robust standard errors",
        "",
        format_table(inference),
        "",
        "Model fit on the same design matrix: "
        f"R2 {inference_stats['r2']:.4f}, adjusted R2 {inference_stats['adj_r2']:.4f}, "
        f"residual SD ${inference_stats['resid_std_err']:,.0f}, "
        f"n = {int(inference_stats['n_obs']):,}, parameters = "
        f"{int(inference_stats['n_params'])}.",
        "",
        "Robust (HC3) standard errors are used because the residual variance grows "
        "with the prediction; the iid column in `coefficients_inference.csv` shows "
        "how much that choice matters.",
        "",
        "Categories are one-hot encoded with the first level dropped, so each "
        "categorical coefficient is a contrast against that baseline level.",
        "",
        "Generated by `python -m src.train`.",
    ]
    (REPORT_DIR / "results.md").write_text("\n".join(text), encoding="utf-8")


def main() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    df = load()
    print(f"rows: {len(df)}  columns: {df.shape[1]}\n")
    print("Experiment ladder (5-fold CV):")

    summary, folds = run_ladder(df)
    _, coefficients = fit_interpretable_ols(df)
    inference = coefficient_table(df)
    inference_stats = inference_summary(df)
    models = fit_final_models(df)

    write_reports(summary, folds, coefficients, inference, inference_stats)

    print("\nFigures:")
    plots.make_all(df, models, summary)

    print("\n" + to_markdown(summary))
    print("\nSaved reports/results.csv, reports/results.md, models/*.joblib")


if __name__ == "__main__":
    main()
