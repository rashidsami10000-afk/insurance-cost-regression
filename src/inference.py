"""Coefficient inference for the interaction model.

`statsmodels` is deliberately not a dependency: it has no build for this
environment's Python/pandas, and the calculation is short enough to verify. The
tests check that this module reproduces scikit-learn's point estimates exactly.

Standard errors are reported both ways:

* ``std_err_iid``  -- the textbook (homoscedastic) standard error.
* ``std_err_hc3``  -- heteroscedasticity-robust (HC3), used for t, p and the CI.

HC3 is the default because the residual plots in this project show the error
variance growing with the prediction; the iid column is kept only to make that
choice visible.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .data import CATEGORICAL, NUMERIC, TARGET
from .features import INTERACTION_COLUMNS, add_interactions

CONFIDENCE = 0.95


def design_matrix(df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Design matrix with an intercept and first-level-dropped dummies."""
    frame = add_interactions(df[NUMERIC + CATEGORICAL])
    numeric = list(NUMERIC) + list(INTERACTION_COLUMNS)

    columns = [np.ones((len(frame), 1))]
    names = ["intercept"]
    for col in numeric:
        columns.append(frame[col].to_numpy(dtype=float).reshape(-1, 1))
        names.append(col)
    for col in CATEGORICAL:
        levels = sorted(frame[col].unique())[1:]  # drop the first level
        values = frame[col].to_numpy()
        for level in levels:
            columns.append((values == level).astype(float).reshape(-1, 1))
            names.append(f"{col}_{level}")

    return np.hstack(columns), names


def _robust_covariance(X: np.ndarray, residuals: np.ndarray, kind: str) -> np.ndarray:
    """Heteroscedasticity-robust covariance: (X'X)^-1 X' diag(e^2) X (X'X)^-1."""
    n, k = X.shape
    xtx_inv = np.linalg.pinv(X.T @ X)
    squared = residuals**2

    if kind == "HC0":
        weights = squared
    elif kind == "HC1":
        weights = squared * n / (n - k)
    elif kind == "HC3":
        leverage = np.sum((X @ xtx_inv) * X, axis=1)
        weights = squared / np.clip(1.0 - leverage, 1e-8, None) ** 2
    else:  # pragma: no cover - guard against typos
        raise ValueError(f"unknown covariance type {kind!r}")

    meat = X.T @ (weights[:, None] * X)
    return xtx_inv @ meat @ xtx_inv


def coefficient_table(df: pd.DataFrame, kind: str = "HC3") -> pd.DataFrame:
    """Point estimates, standard errors, t, p and 95% CI for every term."""
    X, names = design_matrix(df)
    y = df[TARGET].to_numpy(dtype=float)

    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    residuals = y - X @ beta

    n, k = X.shape
    dof = n - k
    sigma2 = float(residuals @ residuals) / dof
    iid_cov = sigma2 * np.linalg.pinv(X.T @ X)
    robust_cov = _robust_covariance(X, residuals, kind)

    std_err_iid = np.sqrt(np.clip(np.diag(iid_cov), 0, None))
    std_err = np.sqrt(np.clip(np.diag(robust_cov), 0, None))
    t_stat = beta / std_err
    p_value = 2 * stats.t.sf(np.abs(t_stat), dof)
    critical = stats.t.ppf(0.5 + CONFIDENCE / 2, dof)

    return pd.DataFrame(
        {
            "term": names,
            "estimate": beta,
            "std_err_robust": std_err,
            "std_err_iid": std_err_iid,
            "t_stat": t_stat,
            "p_value": p_value,
            "ci_low": beta - critical * std_err,
            "ci_high": beta + critical * std_err,
        }
    )


def summary(df: pd.DataFrame, kind: str = "HC3") -> dict[str, float]:
    """Model-level fit statistics, computed from the same design matrix."""
    X, _ = design_matrix(df)
    y = df[TARGET].to_numpy(dtype=float)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    residuals = y - X @ beta

    n, k = X.shape
    ss_res = float(residuals @ residuals)
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1 - ss_res / ss_tot
    return {
        "n_obs": n,
        "n_params": k,
        "resid_dof": n - k,
        "r2": r2,
        "adj_r2": 1 - (1 - r2) * (n - 1) / (n - k),
        "resid_std_err": np.sqrt(ss_res / (n - k)),
    }


def format_table(table: pd.DataFrame) -> str:
    """Markdown table with dollar-scale coefficients and p-values."""
    lines = ["| Term | Estimate | Robust SE | 95% CI | p |", "|---|---:|---:|---|---:|"]
    for row in table.itertuples(index=False):
        p = "< 0.001" if row.p_value < 0.001 else f"{row.p_value:.3f}"
        lines.append(
            f"| `{row.term}` | {row.estimate:,.2f} | {row.std_err_robust:,.2f} | "
            f"[{row.ci_low:,.2f}, {row.ci_high:,.2f}] | {p} |"
        )
    return "\n".join(lines)


if __name__ == "__main__":  # pragma: no cover - manual inspection
    from .data import load

    data = load()
    print(format_table(coefficient_table(data)))
    print()
    for key, value in summary(data).items():
        print(f"{key:>14}: {value:,.4f}")
