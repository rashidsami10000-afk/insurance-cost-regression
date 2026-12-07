"""Tests for the coefficient inference module."""

import numpy as np
import pytest

from src.data import load
from src.inference import coefficient_table, design_matrix, format_table, summary
from src.train import SPECS, build_pipeline


@pytest.fixture(scope="module")
def df():
    return load()


@pytest.fixture(scope="module")
def table(df):
    return coefficient_table(df).set_index("term")


def test_design_matrix_shape(df):
    X, names = design_matrix(df)
    assert X.shape == (len(df), 11)
    assert len(names) == 11
    assert (X[:, 0] == 1).all()


def test_estimates_match_sklearn(df, table):
    """The hand-rolled design matrix must reproduce the pipeline's coefficients."""
    X = df[["age", "bmi", "children", "sex", "smoker", "region"]]
    pipe = build_pipeline(SPECS["ols_bmi_age_smoker"], scale_numeric=False)
    pipe.fit(X, df["charges"])

    fitted = pipe.named_steps["model"]
    matches = {
        "age": fitted.coef_[0],
        "bmi": fitted.coef_[1],
        "children": fitted.coef_[2],
        "bmi_smoker": fitted.coef_[3],
        "age_smoker": fitted.coef_[4],
    }
    for term, expected in matches.items():
        assert table.loc[term, "estimate"] == pytest.approx(expected, abs=1e-8)


def test_interaction_is_overwhelmingly_significant(table):
    assert table.loc["bmi_smoker", "p_value"] < 1e-20
    assert table.loc["bmi_smoker", "estimate"] > 1000


def test_age_interaction_is_null(table):
    assert table.loc["age_smoker", "p_value"] > 0.1


def test_bmi_slope_is_not_significant_for_non_smokers(table):
    """The non-smoker BMI slope is indistinguishable from zero once adjusted."""
    assert table.loc["bmi", "p_value"] > 0.05


def test_confidence_intervals_contain_estimates(table):
    assert (table["ci_low"] < table["estimate"]).all()
    assert (table["ci_high"] > table["estimate"]).all()


def test_robust_standard_errors_differ_from_iid(table):
    """Heteroscedasticity is real here, so the two SEs should not agree."""
    ratio = table["std_err_robust"] / table["std_err_iid"]
    assert (ratio.max() > 1.05) or (ratio.min() < 0.95)


def test_summary_matches_r2(df):
    stats = summary(df)
    assert stats["n_obs"] == len(df)
    assert stats["n_params"] == 11
    assert 0.83 < stats["r2"] < 0.85
    assert np.isfinite(stats["resid_std_err"])


def test_format_table_renders(df):
    rendered = format_table(coefficient_table(df))
    assert rendered.startswith("| Term |")
    assert "bmi_smoker" in rendered
    assert rendered.count("\n") >= 12
